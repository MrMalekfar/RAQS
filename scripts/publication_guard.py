"""Check staged files and every outgoing commit before public publication."""
import argparse
import fnmatch
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / ".github" / "publication-policy.json"
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"),
    re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}"),
)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), "--literal-pathspecs", *args],
                                   stderr=subprocess.PIPE)


def load_policy():
    with POLICY.open(encoding="utf-8-sig") as stream:
        policy = json.load(stream)
    if policy.get("schema_version") != 1:
        raise ValueError("unsupported publication policy schema")
    return policy


def classify_path(name, policy):
    """Return a rejection reason, or None for a classified public path."""
    path = PurePosixPath(name)
    parts = path.parts
    lower = [part.lower() for part in parts]
    if not parts or path.is_absolute() or ".." in parts or "\\" in name:
        return "invalid repository path"
    if any(part in policy["excluded_components"] or part.startswith((".venv", ".env"))
           for part in lower):
        return "excluded local or credential path"
    if any(part.startswith(prefix) for part in lower
           for prefix in policy["excluded_name_prefixes"]):
        return "excluded research or working-copy path"
    if len(parts) == 1:
        return None if name in policy["public_root_files"] else "unclassified root file"
    if name in policy["public_root_files"]:
        return None
    if parts[0] == ".github":
        allowed = ("/".join(parts[1:]) in policy["public_github_files"]
                   or len(parts) == 3 and parts[1] == "workflows"
                   and parts[2] in policy["public_workflows"])
        return None if allowed else "unclassified GitHub configuration"
    if parts[0] == "docs":
        return None if "/".join(parts[1:]) in policy["public_docs"] else "unclassified documentation"
    if parts[0] == "examples":
        if len(parts) == 2 and parts[1] in ("README.md", "PROFILE_CATALOG.md"):
            return None
        if len(parts) < 3 or parts[1] not in policy["public_example_sets"]:
            return "example set requires public classification and provenance"
    elif parts[0] not in policy["public_roots"]:
        return "unclassified directory"
    if path.suffix.lower() not in policy["public_root_extensions"]:
        return "unapproved file type"
    return None


def content_violations(data):
    if b"\x00" in data:
        yield "binary or NUL-containing content"
    if any(pattern.search(data) for pattern in SECRET_PATTERNS):
        yield "possible credential or private key"


def display_path(path):
    """Render a path without recognized credential patterns or control characters."""
    data = path.encode("utf-8")
    for pattern in SECRET_PATTERNS:
        data = pattern.sub(b"[redacted]", data)
    return "".join(char if char.isprintable() else "?" for char in data.decode("utf-8"))


def verified_review(pages, owner, head):
    """Require the repository owner's explicit review marker for this exact head."""
    marker = f"guardrail-reviewed: {head}"
    for page in pages:
        for comment in page:
            login = comment.get("user", {}).get("login", "")
            if (login.lower() == owner.lower() and comment.get("author_association") == "OWNER"
                    and marker in comment.get("body", "").splitlines()):
                return True
    return False


def changed_entries(raw):
    fields = raw.decode("utf-8", errors="strict").split("\0")
    if fields[-1] != "" or (len(fields) - 1) % 2:
        raise ValueError("unexpected Git name-status format")
    for index in range(0, len(fields) - 1, 2):
        yield fields[index], fields[index + 1]


def check_entries(entries, policy, content, mode, scopes=(), reviewed=False):
    violations = []
    checked = set()
    for status, path in entries:
        checked.add(path)
        if any(pattern.search(path.encode("utf-8")) for pattern in SECRET_PATTERNS):
            violations.append((path, "possible credential in repository path"))
        reason = classify_path(path, policy)
        if reason:
            violations.append((path, reason))
        if scopes and not any(fnmatch.fnmatchcase(path, scope) for scope in scopes):
            violations.append((path, "outside the declared issue scope"))
        if not reviewed and any(fnmatch.fnmatchcase(path, rule) for rule in policy["protected_patterns"]):
            violations.append((path, "protected contract requires documented review"))
        if status != "D":
            if mode(path) not in ("100644", "100755"):
                violations.append((path, "symbolic link, submodule or unsupported file mode"))
            elif reason is None:
                violations.extend((path, message) for message in content_violations(content(path)))
    return checked, violations


def staged_mode(path):
    return git("ls-files", "--stage", "--", path).decode().split(" ", 1)[0]


def commit_mode(commit, path):
    return git("ls-tree", commit, "--", path).decode().split(" ", 1)[0]


def check_range(base, head, policy, scopes, reviewed):
    base = git("rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
    head = git("rev-parse", "--verify", "--end-of-options", head + "^{commit}").decode().strip()
    commits = git("rev-list", "--reverse", base + ".." + head).decode().splitlines()
    paths, violations = set(), []
    for commit in commits:
        entries = changed_entries(git("diff-tree", "--root", "-m", "--no-commit-id", "-r",
                                     "--name-status", "-z", "--no-renames", commit))
        affected, problems = check_entries(entries, policy,
                                           lambda path: git("show", f"{commit}:{path}"),
                                           lambda path: commit_mode(commit, path), scopes, reviewed)
        paths.update(affected)
        violations.extend((f"{commit[:10]}:{path}", reason) for path, reason in problems)
    return paths, violations, len(commits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--base", help="inspect all commits in BASE..HEAD")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--scope", action="append", default=[], help="allowed issue path pattern; repeat")
    parser.add_argument("--review-ref", help="recorded authorization or review reference for protected paths")
    parser.add_argument("--review-evidence", type=Path, help="paginated PR comment JSON for exact-head review")
    parser.add_argument("--review-owner", help="repository owner login for review verification")
    args = parser.parse_args(argv)
    if not args.staged and not args.base:
        parser.error("choose --staged, --base, or both")
    if args.review_ref is not None and not args.review_ref.strip():
        parser.error("review reference must be nonempty")
    if args.review_evidence and (args.review_ref or not args.review_owner or not args.base):
        parser.error("CI review evidence requires --review-owner and --base, and cannot use --review-ref")
    try:
        policy = load_policy()
        reviewed = bool(args.review_ref)
        if args.review_evidence:
            head = git("rev-parse", "--verify", "--end-of-options", args.head + "^{commit}").decode().strip()
            with args.review_evidence.open(encoding="utf-8") as stream:
                reviewed = verified_review(json.load(stream), args.review_owner, head)
        paths, violations = set(), []
        if args.staged:
            entries = changed_entries(git("diff", "--cached", "--name-status", "-z", "--no-renames"))
            affected, problems = check_entries(entries, policy, lambda path: git("show", ":" + path),
                                               staged_mode, args.scope, reviewed)
            paths.update(affected)
            violations.extend(problems)
        if args.base:
            affected, problems, count = check_range(args.base, args.head, policy, args.scope, reviewed)
            paths.update(affected)
            violations.extend(problems)
            print(f"Outgoing commits inspected: {count}")
    except (OSError, ValueError, UnicodeError, subprocess.CalledProcessError) as error:
        print(f"Publication check could not complete: {type(error).__name__}", file=sys.stderr)
        return 2
    print(f"Paths inspected: {len(paths)}")
    for path in sorted(paths):
        print(f"  {display_path(path)}")
    for path, reason in sorted(set(violations)):
        print(f"REJECT {display_path(path)}: {reason}", file=sys.stderr)
    if violations:
        print("Publication guard failed; resolve each rejection before pushing.", file=sys.stderr)
        return 1
    print("Publication guard passed. Review public content and issue scope before push.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
