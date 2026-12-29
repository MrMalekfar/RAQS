import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import publication_guard as guard


class PublicationGuardTests(unittest.TestCase):
    def setUp(self):
        self.policy = guard.load_policy()

    def test_public_and_private_paths(self):
        for path in ("examples/literature002/shi2021.json", "rydberg_aoa/physics/x.py",
                     "docs/ROADMAP.md", "examples/README.md", ".githooks/pre-push"):
            self.assertIsNone(guard.classify_path(path, self.policy), path)
        for path in ("examples/ch3_warm_pin001/input.json", "examples/new_study/input.json",
                     ".agents/skills/SKILL.md", "outputs/run.npz", "docs/chapter3-writing.md",
                     "examples/lab006/.env", "examples/lab006/result.npz", "docs/private_notes.md"):
            self.assertIsNotNone(guard.classify_path(path, self.policy), path)

    def test_protected_scope_and_secret_checks(self):
        secret = b"gh" + b"p_" + b"A" * 36
        _, bad = guard.check_entries([("M", "phase0_baseline.json"), ("A", "cli.py")], self.policy,
                                     lambda path: secret if path == "cli.py" else b"{}",
                                     lambda path: "100644", scopes=["phase0_baseline.json"])
        self.assertIn(("phase0_baseline.json", "protected contract requires documented review"), bad)
        self.assertIn(("cli.py", "outside the declared issue scope"), bad)
        self.assertIn(("cli.py", "possible credential or private key"), bad)
        _, bad = guard.check_entries([("M", "phase0_baseline.json")], self.policy,
                                     lambda path: b"{}", lambda path: "100644", reviewed=True)
        self.assertEqual(bad, [])

    def test_credential_in_filename_rejected_and_redacted(self):
        token = "gh" + "p_" + "A" * 36
        path = f"tests/{token}.py"
        _, bad = guard.check_entries([("A", path)], self.policy, lambda name: b"pass",
                                     lambda name: "100644")
        self.assertIn((path, "possible credential in repository path"), bad)
        self.assertEqual(guard.display_path(path), "tests/[redacted].py")
        self.assertNotIn(token, guard.display_path(path))
        message = guard.rejection_message(path, "possible credential in repository path")
        self.assertIn("Remediation:", message)
        self.assertIn("[redacted]", message)
        self.assertNotIn(token, message)

    def test_each_rejection_reason_has_a_concrete_remediation(self):
        self.assertEqual(set(guard.REJECTION_REMEDIATIONS), guard.REJECTION_REASONS)
        self.assertTrue(guard.REJECTION_REASONS)
        for reason, remediation in guard.REJECTION_REMEDIATIONS.items():
            with self.subTest(reason=reason):
                message = guard.rejection_message("docs/example.md", reason)
                self.assertIn("Remediation:", message)
                self.assertIn(remediation, message)
                self.assertTrue(remediation)
        self.assertIn(
            "public_workflows",
            guard.REJECTION_REMEDIATIONS["unclassified GitHub configuration"],
        )
        self.assertIn(
            "content_violations",
            guard.REJECTION_REMEDIATIONS["binary or NUL-containing content"],
        )
        with self.assertRaises(KeyError):
            guard.rejection_message("docs/example.md", "unregistered rejection reason")

    def test_unsupported_mode(self):
        _, bad = guard.check_entries([("A", "cli.py")], self.policy,
                                     lambda path: b"", lambda path: "120000")
        self.assertIn(("cli.py", "symbolic link, submodule or unsupported file mode"), bad)

    def test_owner_approval_is_bound_to_exact_commit(self):
        head = "a" * 40
        review = {
            "user": {"login": "owner"}, "author_association": "OWNER",
            "commit_id": head, "state": "APPROVED",
            "submitted_at": "2026-01-01T00:00:00Z", "id": 1,
        }
        self.assertTrue(guard.verified_review([[review]], "Owner", head))
        self.assertFalse(guard.verified_review([[review]], "owner", "b" * 40))
        self.assertFalse(guard.verified_review([[review]], "other", head))
        self.assertFalse(guard.verified_review([[dict(review, author_association="CONTRIBUTOR")]],
                                               "owner", head))
        self.assertFalse(guard.verified_review([[dict(review, state="COMMENTED")]], "owner", head))
        newer_comment = dict(review, id=2, state="COMMENTED", submitted_at="2026-01-02T00:00:00Z")
        self.assertTrue(guard.verified_review([[review, newer_comment]], "owner", head))
        newer = dict(review, id=3, state="CHANGES_REQUESTED", submitted_at="2026-01-03T00:00:00Z")
        self.assertFalse(guard.verified_review([[review, newer]], "owner", head))

    def test_outbound_history_retains_deleted_and_renamed_private_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args])

            git("init", "-q")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "RAQS test")
            (root / "README.md").write_text("baseline", encoding="utf-8")
            git("add", "README.md")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            local = root / "examples" / "ch3_private"
            local.mkdir(parents=True)
            (local / "input.json").write_text("{}", encoding="utf-8")
            git("add", "examples/ch3_private/input.json")
            git("commit", "-qm", "private addition")
            git("mv", "examples/ch3_private/input.json", "docs-private.json")
            git("commit", "-qm", "rename file")
            git("rm", "docs-private.json")
            git("commit", "-qm", "remove file")
            with patch.object(guard, "ROOT", root):
                _, bad, count = guard.check_range(base, "HEAD", self.policy, (), True)
            self.assertEqual(count, 3)
            self.assertTrue(any("ch3_private/input.json" in name for name, _ in bad))
            self.assertTrue(any("docs-private.json" in name for name, _ in bad))


if __name__ == "__main__":
    unittest.main()
