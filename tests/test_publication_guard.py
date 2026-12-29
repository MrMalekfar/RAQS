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

    def test_low_risk_docs_tests_examples_and_dev_deps_need_no_owner_label(self):
        entries = [("M", path) for path in (
            "docs/literature.md",
            "examples/noise002/profile.json",
            "examples/noise002/manifest.json",
            "tests/test_gui_jobs.py",
            "requirements-dev.txt",
            "requirements-gui.txt",
        )]
        _, bad = guard.check_entries(entries, self.policy, lambda path: b"{}",
                                     lambda path: "100644")
        self.assertEqual(bad, [])

    def test_scientific_reference_and_guardrail_paths_still_need_owner_label(self):
        paths = (
            ".github/publication-policy.json",
            "docs/model-contract.md",
            "docs/benchmark-registry.json",
            "examples/literature002/manifest.json",
            "rydberg_aoa/physics/example.py",
            "tests/fixtures/reference.json",
            "requirements.txt",
        )
        entries = [("M", path) for path in paths]
        _, bad = guard.check_entries(entries, self.policy, lambda path: b"{}",
                                     lambda path: "100644")
        for expected in paths:
            self.assertTrue(any(
                path.endswith(expected)
                and reason == guard.RejectionReason.PROTECTED_CONTRACT_REQUIRES_REVIEW
                for path, reason in bad
            ), expected)

    def test_test_acceptance_changes_require_owner_but_additional_assertions_do_not(self):
        changed_assertion = (
            b"--- a/tests/test_physics.py\n+++ b/tests/test_physics.py\n"
            b"@@ -1 +1 @@\n-assert error < 1e-8\n+assert error < 1e-5\n"
        )
        changed_tolerance = (
            b"@@ -1 +1 @@\n-RTOL = 1e-10\n+RTOL = 1e-7\n"
        )
        changed_cases = (
            b"@@ -1 +1 @@\n"
            b"-@pytest.mark.parametrize('point', [1, 2, 3])\n"
            b"+@pytest.mark.parametrize('point', [1])\n"
        )
        added_assertion = b"@@ -0,0 +1 @@\n+assert error < 1e-8\n"
        added_skip = b"@@ -0,0 +1 @@\n+@pytest.mark.skip(reason='not available')\n"
        self.assertTrue(guard.test_acceptance_change_requires_review(changed_assertion, "M"))
        self.assertTrue(guard.test_acceptance_change_requires_review(changed_tolerance, "M"))
        self.assertTrue(guard.test_acceptance_change_requires_review(changed_cases, "M"))
        self.assertTrue(guard.test_acceptance_change_requires_review(added_skip, "M"))
        self.assertTrue(guard.test_acceptance_change_requires_review(b"", "D"))
        self.assertFalse(guard.test_acceptance_change_requires_review(added_assertion, "A"))
        self.assertFalse(guard.test_acceptance_change_requires_review(
            b"@@ -1 +1 @@\n-input_frequency = 10.0\n+input_frequency = 12.0\n", "M"))

    def test_publication_workflow_only_rechecks_on_relevant_label_events(self):
        workflow = (guard.ROOT / ".github" / "workflows" / "publication-guardrails.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("ready_for_review", workflow)
        self.assertIn("github.event.action != 'labeled'", workflow)
        self.assertIn("github.event.action != 'unlabeled'", workflow)
        self.assertIn("github.event.label.name == 'guardrail-reviewed'", workflow)

    def test_outbound_test_assertion_change_is_protected_without_owner_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args])

            git("init", "-q")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "RAQS test")
            test_path = root / "tests" / "test_science.py"
            test_path.parent.mkdir()
            test_path.write_text("def test_value():\n    assert 1 == 1\n", encoding="utf-8")
            git("add", "tests/test_science.py")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            test_path.write_text("def test_value():\n    assert 1 == 2\n", encoding="utf-8")
            git("add", "tests/test_science.py")
            git("commit", "-qm", "change test acceptance")
            with patch.object(guard, "ROOT", root):
                _, bad, count = guard.check_range(base, "HEAD", self.policy, (), False)
            self.assertEqual(count, 1)
            self.assertTrue(any(
                path.endswith(":tests/test_science.py")
                and reason == guard.RejectionReason.PROTECTED_CONTRACT_REQUIRES_REVIEW
                for path, reason in bad
            ), bad)

    def test_outbound_main_sync_does_not_reclassify_upstream_changes_as_pr_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args])

            git("init", "-q")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "RAQS test")
            (root / "README.md").write_text("base", encoding="utf-8")
            git("add", "README.md")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            git("branch", "-M", "main")

            upstream_doc = root / "docs" / "model-contract.md"
            upstream_doc.parent.mkdir()
            upstream_doc.write_text("model contract", encoding="utf-8")
            git("add", "docs/model-contract.md")
            git("commit", "-qm", "update protected main documentation")
            upstream = git("rev-parse", "HEAD").decode().strip()

            git("checkout", "-qb", "feature", base)
            ordinary_doc = root / "docs" / "literature.md"
            ordinary_doc.parent.mkdir()
            ordinary_doc.write_text("ordinary documentation", encoding="utf-8")
            git("add", "docs/literature.md")
            git("commit", "-qm", "edit ordinary documentation")
            git("merge", "--no-ff", "main", "-m", "sync main")

            with patch.object(guard, "ROOT", root):
                paths, bad, count = guard.check_range(upstream, "HEAD", self.policy, (), False)
            self.assertEqual(count, 2)
            self.assertEqual(paths, {"docs/literature.md"})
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

    def test_owner_acknowledgement_does_not_skip_content_checks(self):
        secret = b"gh" + b"p_" + b"A" * 36
        _, bad = guard.check_entries([("M", "phase0_baseline.json")], self.policy,
                                     lambda path: secret, lambda path: "100644", reviewed=True)
        self.assertIn(("phase0_baseline.json", "possible credential or private key"), bad)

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
