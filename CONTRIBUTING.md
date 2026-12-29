# Contributing to RAQS

RAQS is a scientific research workbench. Begin with the [roadmap](docs/ROADMAP.md)
and an issue at the appropriate milestone. The [agent development requirements](docs/agent-development.md)
apply to both human and AI-assisted contributions.

1. Establish the objective, scope, reproducible baseline, dependencies and measurable acceptance criteria in the issue.
2. Create an isolated branch from current `main`, using `codex/<issue>-<short-name>` for Codex work. Read [AGENTS.md](AGENTS.md) and relevant physical contracts.
3. Implement through the normal entry points. Preserve scientific assumptions, profile compatibility and reference values unless the issue explicitly authorizes a reviewed change.
4. Run relevant tests and independent checks. Record commands, pass/fail/skip outcomes, numerical settings, input hashes, sources and limitations.
5. Explicitly stage only classified public changes. Run `python scripts/publication_guard.py --staged`, then after committing run `python scripts/publication_guard.py --base origin/main`. Use repeated `--scope` patterns for the issue's allowed paths. For a protected path, use `--review-ref` with the authorized issue or review link. This flag is a recorded declaration; CI and the maintainer still review the actual changes. The path/content guard always applies.
6. Open a draft PR using the template. The maintainer reviews scope, scientific evidence and required checks. Protected changes require the repository owner's **Approve** review on the current PR head. A new commit invalidates that approval for the publication check; approve the new head after reviewing it. The publication guard continues to check paths, scope, credentials, file modes and content independently. Keep unfinished cases open.

Enable the committed pre-push hook for a development checkout after inspecting
any existing hook configuration: `git config core.hooksPath .githooks`.
For an isolated worktree, use the worktree-specific Git configuration when
enabled. The hook checks all outgoing refs, including a new branch relative
to its remote's tracked `main`. Set `RAQS_GUARD_REVIEW_REF` to the authorized
issue/review for protected changes, and `RAQS_GUARD_PYTHON` to the intended
Python interpreter if needed. Fetch the remote before pushing. Run the
explicit staged check as well; the hook cannot protect an unreviewed index.
CI verifies an owner approval bound to the exact PR head and enforces the path/content policy. It does not need a separate comment or label.

Curated public source, tests, profiles, documentation and packaging belong in the repository. Local outputs, thesis inputs, private research configurations and personal agent settings remain outside publication. Consult [publication policy](.github/publication-policy.json) and review all outgoing commits before push. Local checks cannot guarantee detection of all sensitive content.

For physics changes, include an independent analytic, numerical or literature comparison appropriate to the model. Consult the [benchmark registry](docs/benchmark-registry.json) for the scope of existing references. Compare actual observables with declared units, uncertainty and tolerances. A test failure is evidence for investigation, not authorization to change its baseline.

Run the appropriate tests using the documented development environment. The [test guide](tests/README.md) provides selections and skip semantics. GitHub CI runs core Windows/Linux and GUI Windows tests; release candidates additionally require installed Windows smoke tests.
