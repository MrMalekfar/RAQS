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
TEST_ACCEPTANCE_PATTERN = re.compile(
    r"\bassert(?:_[a-z][a-z0-9_]*)?\b"
    r"|\b(?:self\.)?assert[A-Z]\w*\b"
    r"|\bpytest\s*\.\s*(?:approx|raises|mark\s*\.\s*parametrize)\b"
    r"|\bdef\s+test_[a-z0-9_]+\b"
    r"|\braises\b"
    r"|\b(?:atol|rtol|abs_tol|rel_tol|tolerance|threshold|criterion|criteria|"
    r"baseline|expected|reference|acceptance|residual|convergence|epsilon|"
    r"epsabs|epsrel|metric_rtol|coherence_rtol|limit|floor|ceiling|gate|"
    r"golden|oracle|truth|target|maximum|minimum|upper_bound|lower_bound|budget)\w*\b",
    re.IGNORECASE,
)
TEST_DISABLE_PATTERN = re.compile(
    r"\b(?:pytest\s*\.\s*(?:skip|importorskip)|"
    r"pytest\s*\.\s*mark\s*\.\s*(?:skip|skipif|xfail)|"
    r"unittest\s*\.\s*skip(?:If|Unless)?|skipif|xfail)\b",
    re.IGNORECASE,
)


class RejectionReason:
    INVALID_REPOSITORY_PATH = "invalid repository path"
    EXCLUDED_LOCAL_OR_CREDENTIAL_PATH = "excluded local or credential path"
    EXCLUDED_RESEARCH_OR_WORKING_COPY_PATH = "excluded research or working-copy path"
    UNCLASSIFIED_ROOT_FILE = "unclassified root file"
    UNCLASSIFIED_GITHUB_CONFIGURATION = "unclassified GitHub configuration"
    UNCLASSIFIED_DOCUMENTATION = "unclassified documentation"
    EXAMPLE_SET_REQUIRES_CLASSIFICATION_AND_PROVENANCE = (
        "example set requires public classification and provenance"
    )
    UNCLASSIFIED_DIRECTORY = "unclassified directory"
    UNAPPROVED_FILE_TYPE = "unapproved file type"
    BINARY_OR_NUL_CONTENT = "binary or NUL-containing content"
    POSSIBLE_CREDENTIAL_OR_PRIVATE_KEY = "possible credential or private key"
    POSSIBLE_CREDENTIAL_IN_PATH = "possible credential in repository path"
    OUTSIDE_DECLARED_ISSUE_SCOPE = "outside the declared issue scope"
    PROTECTED_CONTRACT_REQUIRES_REVIEW = "protected contract requires documented review"
    UNSUPPORTED_FILE_MODE = "symbolic link, submodule or unsupported file mode"


REJECTION_REASONS = frozenset(
    value for name, value in vars(RejectionReason).items() if name.isupper()
)
REJECTION_REMEDIATIONS = {
    RejectionReason.INVALID_REPOSITORY_PATH: (
        "use a repository-relative path without parent traversal or backslashes"
    ),
    RejectionReason.EXCLUDED_LOCAL_OR_CREDENTIAL_PATH: (
        "keep local environments, credentials, and caches out of the public commit"
    ),
    RejectionReason.EXCLUDED_RESEARCH_OR_WORKING_COPY_PATH: (
        "keep research inputs, outputs, and personal working copies outside the public commit"
    ),
    RejectionReason.UNCLASSIFIED_ROOT_FILE: (
        "classify the file in public_root_files after review, or remove it from the commit"
    ),
    RejectionReason.UNCLASSIFIED_GITHUB_CONFIGURATION: (
        "classify the exact path in public_github_files, or the workflow filename in "
        "public_workflows, after review; otherwise remove it from the commit"
    ),
    RejectionReason.UNCLASSIFIED_DOCUMENTATION: (
        "classify the exact path in public_docs after review, or remove it from the commit"
    ),
    RejectionReason.EXAMPLE_SET_REQUIRES_CLASSIFICATION_AND_PROVENANCE: (
        "add the example set to public_example_sets with provenance, or "
        "keep it outside the public commit"
    ),
    RejectionReason.UNCLASSIFIED_DIRECTORY: (
        "classify the directory in public_roots after review, or remove it from the commit"
    ),
    RejectionReason.UNAPPROVED_FILE_TYPE: (
        "use an approved file extension, or add the extension to "
        "public_root_extensions after review"
    ),
    RejectionReason.BINARY_OR_NUL_CONTENT: (
        "remove the artifact or convert it to text; to publish binary bytes, update and test "
        "content_violations to explicitly allow that format"
    ),
    RejectionReason.POSSIBLE_CREDENTIAL_OR_PRIVATE_KEY: (
        "remove the secret-like value and scan again; revoke and rotate it first "
        "if it is a real credential"
    ),
    RejectionReason.POSSIBLE_CREDENTIAL_IN_PATH: (
        "rename the file to remove credential-like text; revoke and rotate it first "
        "if it contains a real credential"
    ),
    RejectionReason.OUTSIDE_DECLARED_ISSUE_SCOPE: (
        "move the file into the declared issue scope or update the task scope before committing"
    ),
    RejectionReason.PROTECTED_CONTRACT_REQUIRES_REVIEW: (
        "have the repository owner apply the guardrail-reviewed label to the current PR head"
    ),
    RejectionReason.UNSUPPORTED_FILE_MODE: (
        "replace the link or submodule with an intentionally reviewed regular file"
    ),
}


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
        return RejectionReason.INVALID_REPOSITORY_PATH
    if any(part in policy["excluded_components"] or part.startswith((".venv", ".env"))
           for part in lower):
        return RejectionReason.EXCLUDED_LOCAL_OR_CREDENTIAL_PATH
    if any(part.startswith(prefix) for part in lower
           for prefix in policy["excluded_name_prefixes"]):
        return RejectionReason.EXCLUDED_RESEARCH_OR_WORKING_COPY_PATH
    if len(parts) == 1:
        return None if name in policy["public_root_files"] else RejectionReason.UNCLASSIFIED_ROOT_FILE
    if name in policy["public_root_files"]:
        return None
    if parts[0] == ".github":
        allowed = ("/".join(parts[1:]) in policy["public_github_files"]
                   or len(parts) == 3 and parts[1] == "workflows"
                   and parts[2] in policy["public_workflows"])
        return None if allowed else RejectionReason.UNCLASSIFIED_GITHUB_CONFIGURATION
    if parts[0] == "docs":
        return None if "/".join(parts[1:]) in policy["public_docs"] else RejectionReason.UNCLASSIFIED_DOCUMENTATION
    if parts[0] == "examples":
        if len(parts) == 2 and parts[1] in ("README.md", "PROFILE_CATALOG.md"):
            return None
        if len(parts) < 3 or parts[1] not in policy["public_example_sets"]:
            return RejectionReason.EXAMPLE_SET_REQUIRES_CLASSIFICATION_AND_PROVENANCE
    elif parts[0] not in policy["public_roots"]:
        return RejectionReason.UNCLASSIFIED_DIRECTORY
    if path.suffix.lower() not in policy["public_root_extensions"]:
        return RejectionReason.UNAPPROVED_FILE_TYPE
    return None


def content_violations(data):
    if b"\x00" in data:
        yield RejectionReason.BINARY_OR_NUL_CONTENT
    if any(pattern.search(data) for pattern in SECRET_PATTERNS):
        yield RejectionReason.POSSIBLE_CREDENTIAL_OR_PRIVATE_KEY


def test_acceptance_change_requires_review(diff, status=None):
    """Flag removed/changed test gates and newly added skip/xfail behavior."""
    if status == "D":
        return True
    if isinstance(diff, bytes):
        diff = diff.decode("utf-8", errors="replace")
    for line in diff.splitlines():
        if not line or line[0] not in "+-" or line.startswith(("+++", "---")):
            continue
        marker, code = line[0], line[1:].split("#", 1)[0].strip()
        if not code:
            continue
        if marker == "-" and TEST_ACCEPTANCE_PATTERN.search(code):
            return True
        if marker == "+" and TEST_DISABLE_PATTERN.search(code):
            return True
    return False


def changed_test_criteria_paths(entries, diff_for_path):
    """Return test files whose existing acceptance gate may have changed."""
    paths = set()
    for status, path in entries:
        if path.startswith("tests/") and path.lower().endswith(".py"):
            if test_acceptance_change_requires_review(diff_for_path(path), status):
                paths.add(path)
    return paths


def protected_path(path, policy):
    return any(fnmatch.fnmatchcase(path, rule) for rule in policy["protected_patterns"])


def display_path(path):
    """Render a path without recognized credential patterns or control characters."""
    data = path.encode("utf-8")
    for pattern in SECRET_PATTERNS:
        data = pattern.sub(b"[redacted]", data)
    return "".join(char if char.isprintable() else "?" for char in data.decode("utf-8"))


def rejection_message(path, reason):
    """Render a safe rejection with a concrete next step."""
    remediation = REJECTION_REMEDIATIONS[reason]
    return f"REJECT {display_path(path)}: {reason}. Remediation: {remediation}."


def changed_entries(raw):
    fields = raw.decode("utf-8", errors="strict").split("\0")
    if fields[-1] != "" or (len(fields) - 1) % 2:
        raise ValueError("unexpected Git name-status format")
    for index in range(0, len(fields) - 1, 2):
        yield fields[index], fields[index + 1]


def check_entries(entries, policy, content, mode, scopes=(), reviewed=False,
                  test_criteria_paths=()):
    violations = []
    checked = set()
    for status, path in entries:
        checked.add(path)
        if any(pattern.search(path.encode("utf-8")) for pattern in SECRET_PATTERNS):
            violations.append((path, RejectionReason.POSSIBLE_CREDENTIAL_IN_PATH))
        reason = classify_path(path, policy)
        if reason:
            violations.append((path, reason))
        if scopes and not any(fnmatch.fnmatchcase(path, scope) for scope in scopes):
            violations.append((path, RejectionReason.OUTSIDE_DECLARED_ISSUE_SCOPE))
        if not reviewed and (protected_path(path, policy) or path in test_criteria_paths):
            violations.append((path, RejectionReason.PROTECTED_CONTRACT_REQUIRES_REVIEW))
        if status != "D":
            if mode(path) not in ("100644", "100755"):
                violations.append((path, RejectionReason.UNSUPPORTED_FILE_MODE))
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
        parents = git("rev-list", "--parents", "-n", "1", commit).decode().split()[1:]
        if len(parents) > 1:
            entries = list(changed_entries(git("show", "--format=", "--name-status", "-z",
                                               "--no-renames", "--remerge-diff", commit)))

            def diff_for_path(path):
                return git("show", "--format=", "--no-ext-diff", "--unified=0",
                            "--remerge-diff", commit, "--", path)
        else:
            entries = list(changed_entries(git("diff-tree", "--root", "--no-commit-id", "-r",
                                               "--name-status", "-z", "--no-renames", commit)))

            def diff_for_path(path):
                if not parents:
                    return b""
                return git("diff", "--no-ext-diff", "--unified=0", parents[0], commit,
                            "--", path)

        criteria_paths = changed_test_criteria_paths(entries, diff_for_path)
        affected, problems = check_entries(entries, policy,
                                           lambda path: git("show", f"{commit}:{path}"),
                                           lambda path: commit_mode(commit, path), scopes, reviewed,
                                           criteria_paths)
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
    parser.add_argument("--owner-reviewed", action="store_true",
                        help="owner applied the protected-change label to this PR head")
    args = parser.parse_args(argv)
    if not args.staged and not args.base:
        parser.error("choose --staged, --base, or both")
    if args.review_ref is not None and not args.review_ref.strip():
        parser.error("review reference must be nonempty")
    try:
        policy = load_policy()
        reviewed = bool(args.review_ref or args.owner_reviewed)
        paths, violations = set(), []
        if args.staged:
            entries = list(changed_entries(git("diff", "--cached", "--name-status", "-z", "--no-renames")))
            criteria_paths = changed_test_criteria_paths(
                entries, lambda path: git("diff", "--cached", "--no-ext-diff", "--unified=0", "--", path))
            affected, problems = check_entries(entries, policy, lambda path: git("show", ":" + path),
                                               staged_mode, args.scope, reviewed, criteria_paths)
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
        print(rejection_message(path, reason), file=sys.stderr)
    if violations:
        print("Publication guard failed; resolve each rejection before pushing.", file=sys.stderr)
        return 1
    print("Publication guard passed. Review public content and issue scope before push.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
