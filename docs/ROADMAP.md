# RAQS product and development roadmap

**Status:** Adopted roadmap. Version targets are planned releases; acceptance is tracked in GitHub Issues and Milestones. Dates and effort estimates can be assigned after the first planning iteration.

## Product direction

Develop RAQS into a reusable, open-source research workbench for modeling Rydberg-atom RF sensing, reproducing published atomic and optical responses, and studying receiver and array performance. The same documented profile contracts should support the GUI, CLI, Python API, reproducible benchmarks and automated evaluation. Scientific assumptions, numerical limits and evidence must remain visible to users.

Primary users are atomic-physics researchers, RF and antenna engineers, and developers extending or reproducing simulations. Keep the existing prepared-channel RAQS pipeline available as a reference when adding model capabilities. Follow `AGENTS.md`, the [architecture](../architecture.md), the [research guide](README.md) and the [Literature contract](literature.md).

## Starting point (December 2026)

- Public MIT-licensed repository with default branch `main` and a published Windows installer release `v0.1.0`.
- Core CI on Windows and Linux, GUI CI on Windows, and an installer workflow that builds, smoke-tests and publishes tag releases. Its current installation layout uses a separate directory for each version.
- Existing profile execution, EIT/IF/DoA, noise, thermal models and numerical certification. The Literature extension and Shi/Su benchmarks were integrated into `main` through [PR #14](https://github.com/MrMalekfar/RAQS/pull/14); their published release acceptance remains part of v0.2.0.
- Seven release milestones and the initial v0.2/v0.3 issue backlog have been created. Discussions is enabled and the RAQS Roadmap project exists; board configuration and release governance readiness are tracked in G02/G03.
- The v0.2 foundation introduces a shared version, contribution guide, guardrail policy, benchmark registry and changelog. In-app updates are the v0.3 milestone.

## Release milestones

Create these as GitHub Milestones. Each milestone closes when its required issues are complete, the release candidate passes its defined gates and its corresponding release has been published. Defer lower-priority issues to a later milestone if the scope changes. Major scientific additions may be shipped as explicitly experimental capabilities.

| Target | Milestone | User outcome | Acceptance gate |
|---|---|---|---|
| v0.2.0 | Reproducible baseline and project governance | Install and run the documented current RAQS capabilities; understand the examples, supported scope and contribution workflow. | Reviewed Literature integration; passing required CI; versioned, tested installer; executable profile examples; provenance-backed Shi/Su evidence and clearly stated limits; operational agent guardrails demonstrated before concurrent feature development. |
| v0.3.0 | Distribution and in-app updates | Users can discover and install a new stable Windows version from inside RAQS and retain their research data. | Version source agrees at runtime and in the release; update tests cover no update, newer/older version, offline/error, invalid asset and interruption; upgrade and rollback smoke tests pass. |
| v0.4.0 | General model and benchmark framework | Researchers can declare supported effective models and compare against a published theoretical or measured reference without custom core code for each paper. | Existing prescribed/experimental/Literature contracts remain compatible; independent operator and solver parity, density certification and convergence evidence; at least one additional well-documented benchmark. |
| v0.5.0 | Atomic and optical realism | Users can opt into documented extensions for multilevel preparation, relaxation and optical geometry where the supporting data and numerical model permit. | Analytic limiting cases, independent reference comparisons and profiles with declared physical inputs; documented uncertainty and unsupported regimes. |
| v0.6.0 | RF receiver and array generalization | Researchers can study calibrated readout, additional RF/array scenarios, and the limits of sensing and estimation. | Synthetic truth controls, phase and steering convention checks, noise statistics and convergence; extensions such as multi-source and elevation only after separate model and DoA acceptance. |
| v0.7.0 | Research usability and performance | A researcher can manage profiles, run studies, compare saved results, export figures and use a documented programmatic interface. | GUI/CLI/API agreement, portable profile examples, reproducible exports and before/after performance evidence at fixed accuracy; installation and upgrade regression checks. |
| v1.0.0 | Stable research platform | A documented, versioned public interface with reproducible results, a stable update path and a contributor ecosystem. | Supported compatibility matrix; complete benchmark registry; regression and scientific evidence gates; reproducible release and update paths; user and developer documentation; no release-blocking issues. |

v0.2 and v0.3 take priority. The scientific work in subsequent milestones can begin in parallel where its prerequisites are met. Do not promise experimental agreement, general optical pumping, arbitrary coherent loops or multi-source performance until the corresponding evidence exists.

## Initial issue backlog

The following items define individual GitHub issues. The initial backlog is tracked in [v0.2.0](https://github.com/MrMalekfar/RAQS/milestone/5) and [v0.3.0](https://github.com/MrMalekfar/RAQS/milestone/1). Each issue's description includes objective, affected interfaces, acceptance checks, dependencies and applicable scientific contracts. P0 blocks its milestone, P1 is planned scope, P2 is optional scope. `agent-ready` is applied only once the boundaries and checks are explicit.

### v0.2.0 — Reproducible baseline and project governance

| ID | Priority | Issue title | Completion evidence |
|---|---|---|---|
| G01 | P0 | Integrate the reviewed Literature mode and benchmark profiles | PR updates `main`, required core/GUI checks pass, and Shi and Su profiles are runnable from public entry points. |
| G02 | P0 | Establish RAQS Roadmap project, milestone and issue conventions | GitHub milestone/issue links, project views and fields, agent task format, clear ownership and dependencies. |
| G03 | P0 | Establish pull request, branch protection and publication policy | PR template, public contribution guide, code/research boundaries, ruleset with verified checks; no required dependency on a second human when one maintainer is available. |
| G04 | P0 | Define benchmark registry and evidence classifications | For each example identify source, input hash, units, model scope, reference method, tolerance, code version and validation status; Shi theory and Su experimental comparison classified separately. |
| G05 | P0 | Establish canonical version and release notes | One product version used by app, CLI, documentation build and installer; changelog/release-note workflow; version tied to tag on release. |
| G06 | P0 | Gate release on CI and installed application checks | Build from a reviewed commit; tag/release workflow verifies test results and installer smoke; release assets include integrity information; installer smoke covers Literature and representative ordinary profiles. |
| G07 | P1 | Make public examples and installation easy to discover | README badges and links, example catalog with valid paths, quick-start instructions, supported capabilities and limitations. |
| G08 | P1 | Enable dependency and repository security checks | Dependabot policies for Python and Actions, public secret/dependency/code scanning, dependency upgrades reviewed against numerical baselines. |
| G09 | P0 | Establish agent instruction, task and permission contracts | Public agent instructions, scoped task/PR templates, permission matrix and escalation boundaries; local research instructions and settings remain outside public publication. See [agent development requirements](agent-development.md). |
| G10 | P0 | Enforce public publication and protected-path guardrails | Deterministic local preflight on staged paths and outbound commit range, matching CI enforcement, restricted branch/release permissions; adversarial fixtures demonstrate rejection of excluded files and unauthorized protected-contract changes. Depends on G03 and G09. |
| G11 | P0 | Establish canonical agent context and decision records | Versioned architecture/physical contracts, benchmark manifest and concise accepted decision records; recover an interrupted issue from its branch and review evidence without dependence on private chat. Depends on G04 and G09. |
| G12 | P0 | Demonstrate agent workflow and independent verification | Pilot a representative issue from task contract through isolated implementation, preflight, independent review, CI and maintainer acceptance. Test missing evidence, scope drift, numerical regression and failed-run handling. Depends on G09–G11. |

### v0.3.0 — Distribution and in-app updates

| ID | Priority | Issue title | Completion evidence |
|---|---|---|---|
| U01 | P0 | Specify stable and preview release channels and update manifest | Document version comparison, asset platform/architecture, checksums, authenticity trust model and metadata generated from the exact release; stable is default. Depends on G05–G06. |
| U02 | P0 | Implement release discovery and update notification | GUI About and Check for Updates, optional periodic check with a timeout, local cache, no mandatory network dependency, clear release notes. |
| U03 | P0 | Implement verified download and installer handoff | Size and integrity checks, HTTPS and approved release origin, verified release metadata, cancel/retry and explicit user approval; app exits only after safe handoff. |
| U04 | P0 | Implement upgrade, data preservation and rollback tests | Install old and new builds on Windows CI; verify previous profiles/results remain accessible, shortcuts launch new version, failed update leaves previous version runnable, and supported rollback works. |
| U05 | P1 | Publish versioned user documentation on GitHub Pages | Public installation, updating, profiles, examples, API and scientific-scope pages; stable docs identify their release. |

### v0.4.0 — General model and benchmark framework

| ID | Priority | Issue title | Completion evidence |
|---|---|---|---|
| M01 | P0 | Specify versioned model interfaces and capability boundaries | Document basis, operators, rate units, frames, solver and observable contracts. Preserve ordinary RAQS initialization and model defaults. |
| M02 | P0 | Unify stationary model primitives with independent parity checks | Shared primitives where physics permits, explicit opt-in graph capabilities, independent Lindblad action, density and rank validation on representative declared inputs. |
| M03 | P0 | Extend reusable reference comparison and benchmark metadata | Supported observables, axis/grid alignment, units, uncertainty and normalization are explicit. Reference data cannot silently alter inputs or tolerances. |
| M04 | P0 | Publish additional curated literature benchmark | Source and extraction method documented; run and comparison reproducible from versioned profiles; limitations and residuals reported. |
| M05 | P1 | Provide validated schema/editor support for supported effective models | Schema examples, invalid declaration rejection, round-trip and GUI/CLI compatibility. |

### v0.5.0 — Atomic and optical realism

| ID | Priority | Issue title | Completion evidence |
|---|---|---|---|
| A01 | P0 | Specify multilevel state preparation and transition selection | Explicit quantum states and polarization, independently checked selection rules, energy/order conventions and external population reservoir assumptions. |
| A02 | P0 | Extend thermal and optical geometry models | Declared beam profile, geometry, Doppler averaging and convergence controls; reproduce zero-temperature and collinear limits. |
| A03 | P1 | Add optional open-system population and optical pumping models | Explicit preparation, return and loss channels where justified; positivity, trace/budget and reference tests appropriate to the declared state space. |
| A04 | P1 | Benchmark optical spectroscopy against accessible measured data | Source provenance, matched apparatus/declarations, measured units/uncertainty, residuals and numerical error separated from model error. |

### v0.6.0 — RF receiver and array generalization

| ID | Priority | Issue title | Completion evidence |
|---|---|---|---|
| R01 | P0 | Specify and validate calibrated RF/optical readout | Physical conversion chain, units, detector/noise assumptions, independent reference and limiting-case controls. |
| R02 | P0 | Extend array geometry and estimation capability contracts | Geometry, steering, phase, covariance, measurement and estimator compatibility documented and tested. |
| R03 | P1 | Evaluate elevation and multiple-source extensions | Deliver design and synthetic truth studies before enabling new production modes. Preserve sensor/snapshot ordering. |
| R04 | P1 | Benchmark sensitivity, uncertainty and detection performance | Independent null calibration, repeatable seeds and statistical intervals; document where empirical hardware comparison is possible. |

### v0.7.0 and v1.0.0 — Usability and stable API

| ID | Target | Priority | Issue title | Completion evidence |
|---|---|---|---|---|
| W01 | v0.7.0 | P0 | Define standard Python package and public API | Installable package, documented entry points, dependency metadata, stable profile and result access. |
| W02 | v0.7.0 | P0 | Improve GUI profile library and result comparisons | Searchable descriptive examples, validation feedback, run/replay/compare, consistent exported metadata. |
| W03 | v0.7.0 | P1 | Improve computation and campaign performance | Baseline timing and memory measurements, same physical parameters and accuracy gates, independent comparison of optimized and reference solvers. |
| W04 | v0.7.0 | P1 | Define extension and automation interface | Document integration and extension boundaries; example consumes declared model inputs/results without bypassing validation. |
| S01 | v1.0.0 | P0 | Freeze supported interfaces and migration policy | Compatibility matrix, schema evolution/migration tests, deprecated interface policy and documented experimental interfaces. |
| S02 | v1.0.0 | P0 | Perform final scientific and product acceptance | Release-specific benchmark matrix, independent scientific review, full numerical regression and installed upgrade/rollback tests. |
| S03 | v1.0.0 | P0 | Publish stable release and maintained documentation | User guide, API, contributor guide, changelog, verified assets, quick-start and reproducible benchmark recipes. |

## GitHub operating model

### Planning and collaboration

Create one GitHub Project named **RAQS Roadmap**. Keep the repository Issues and Milestones as the source for scope, acceptance and release completion. In the Project, use `Status` (Backlog, Ready, In Progress, Review, Done), `Priority` (P0, P1, P2), `Area` (Physics, Numerics, Literature, RF/DoA, GUI/API, Distribution, DevOps/Docs), `Iteration`, and `Target date`. Use a separate label `blocked` where a dependency prevents progress. A `Ready` issue has an owner or prospective implementer, clear acceptance criteria and an identified baseline; use the issue dependency links or issue text for prerequisite tracking.

Views: Roadmap grouped by milestone, agent work board grouped by status, issue table grouped by area and priority, and release-blocker view filtered by P0 and the active milestone. Add matching RAQS issues automatically, move PR-linked work to review as appropriate and archive only completed work. Use built-in Projects automation before introducing a custom integration.

Use a small label set with reusable prefixes:

- `type: bug`, `type: feature`, `type: scientific-validation`, `type: documentation`, `type: maintenance`.
- `area: physics`, `area: numerics`, `area: literature`, `area: sensing-doa`, `area: gui-api`, `area: distribution`, `area: devops`.
- `priority: P0`, `priority: P1`, `priority: P2`, `agent-ready`, `blocked`, `needs-evidence`, `breaking-change`.

Provide issue forms for bug reports, feature requests and scientific benchmark requests. A scientific request includes source/DOI, observables and units, parameter provenance, comparison target, numerical/extraction uncertainty, and a description of what would constitute success. Enable Discussions for ideas, usage questions and scientific interpretations; convert concrete accepted work into issues. Use GitHub Pages for public, release-aware documentation.

### Agent development protocol

The maintainer is responsible for scope, physical assumptions, acceptance limits, integration and release decisions. AI agents can prepare plans, implement scoped issues, run tests, review each other's work, and prepare evidence. The workflow is intentionally provider-independent, and can operate with local Codex sessions, other authorized agents or contributors.

The [agent development requirements](agent-development.md) define the guardrails, durable context, authorization boundaries, verification requirements and failure-recovery procedures that must be implemented and exercised during v0.2.0 (G09–G12). They are prerequisites for parallel agent-led feature development.

| Role | Responsibility |
|---|---|
| Product/triage | Refine prioritized requests into issues with acceptance criteria and dependencies. |
| Physics/model | Establish declared scientific assumptions and conventions, derive equations and build explicit model extensions. |
| Numerics/QA | Independently assess operators, solvers, convergence, regressions and statistical evidence. |
| Software engineering | Implement production APIs, GUI/CLI and integration, maintain compatibility. |
| Release/documentation | Prepare versioned artifacts, user guide, upgrade tests, release notes and provenance. |

One issue is the unit of work. Start a dedicated `codex/<issue>-<short-name>` branch from current `main` and use an isolated checkout for concurrent tasks. Avoid simultaneous edits to the same parser, model or solver unless the tasks have an explicit dependency. Each agent reads `AGENTS.md`, the issue and relevant contracts, records the affected baseline, changes only the authorized feature, and opens a draft PR linked to the issue. PR descriptions identify implemented behavior, source paths/functions, tests and actual pass/fail/skip counts, scientific assumptions, limitations, and profile/schema/compatibility impact. Independent review precedes merging. If the maintainer is the only reviewer, retain a workable human approval path and record the independent review evidence; do not make a machine-generated review equivalent to an independent GitHub account approval.

Every change in physical interpretation or tolerance needs written justification and reference evidence. Keep historical baselines and seeds fixed for regression diagnosis. Maintain a curated public allowlist: runtime code, tests, reusable examples, public documentation, provenance-backed reference data, packaging and CI. Keep outputs, personal research campaigns, thesis inputs, archives, local agent settings, and credentials outside published commits. The release PR explicitly lists included public paths and checks them against this boundary.

### CI and repository protection

Build on `.github/workflows/tests.yml` and the Windows installer workflow. Add required checks for core Windows, core Linux and GUI Windows, once their actual check names are confirmed from successful PR runs. Add a narrowly scoped style/configuration check and selected public-profile/schema checks. Run slow physics and numerical convergence tests on a scheduled or manually triggered workflow and require the relevant evidence for science-impacting PRs. Test installer builds on relevant changes to the runtime and GUI, not only packaging paths; avoid making a path-filtered workflow an unconditional required check unless it always reports a usable status.

Configure `main` ruleset after confirming CI contexts: require pull requests and passing checks, block force pushes and deletion, resolve review conversations, and use squash merge for isolated changes. Use tag protection for release tags and restrict release publication to the designated maintainer/release path. Keep GitHub Action permissions minimal, pin third-party actions using verified release references, and configure concurrency and short artifact retention where appropriate. Enable Dependabot version/security updates, secret scanning with push protection, CodeQL or equivalent public code scanning and dependency review when available. Review every dependency upgrade against the existing scientific and numerical regression contracts.

### Release and update architecture

Use semantic releases (`vMAJOR.MINOR.PATCH`, with optional prerelease suffix) and keep current product version in a single maintained source. Stable releases should come from tested commits reachable from `main`. PR labels categorize generated release notes; a manually reviewed scientific-scope section lists model changes and validation caveats. Use GitHub Releases as the versioned download channel and GitHub Actions for builds and tests. Generate `RAQS-Setup.exe`, SHA-256 integrity information, a versioned update manifest and optional software bill of materials. Prefer immutable releases and release attestations where supported. Observe the current installer’s side-by-side version mechanism and preserve user documents/results outside the installation directory.

Proposed Windows update behavior:

1. The application displays its installed version in About. A manual or optionally scheduled check reads metadata from the project's GitHub release channel; network failure leaves local operation usable.
2. Compare parsed semantic versions, select the supported architecture/OS, and offer release notes and size. Default to the stable channel; prereleases are opt-in.
3. If the user selects Download and Install, stage the verified installer in a temporary location. Reject invalid or unexpected origin, asset identity or digest; use supported signed/attested release metadata as an authenticity control separate from a raw SHA-256 checksum. Do not run downloaded code automatically on notification.
4. Close safely when no calculation is in progress, run the existing installer under the user's account, and validate the new version/shortcut. On failure retain the previous version and report the failure. Preserve profiles, research outputs, settings and atomic-data caches.
5. Test clean installation, upgrade, failure recovery, explicit rollback, offline use and stable/preview selection. Keep the release assets publicly accessible; no custom update server is required for the initial Windows implementation.

## Cost and tool choices

| GitHub capability | Use in RAQS |
|---|---|
| Issues, milestones, Projects and Discussions | Work tracking, release scope, agent coordination, questions and design discussion. |
| Actions with standard public-repository runners | Cross-platform tests, scheduled validation, packaging, security analysis and documentation deployment. Use bounded jobs and retention; larger runners and separate AI usage can incur costs. |
| Rulesets, PRs and reviews | Protect the stable branch and release history. |
| Releases, generated notes and attestations | Installer delivery, version history, reproducibility and update integrity. |
| GitHub Pages | Public manuals, roadmap and release-aware benchmark documentation. |
| Dependabot, CodeQL and secret scanning | Dependency and code maintenance, security alerts and prevention of accidental secret publication. |
| Repository insights | Monitor release downloads, issue cycle times, CI health and unresolved blockers. |

There is no requirement to buy a GitHub AI plan or use always-on agents. Keep CI deterministic; intelligent agents work on scoped GitHub issues with existing authorized tools. If a cloud agent or premium runner is later selected, review its own allowance and costs first.

## First implementation iteration

1. Review and approve milestone scope; create GitHub milestones, labels, Project and the v0.2/v0.3 issue backlog. Assign the initial active milestone to v0.2.0.
2. Create and review the Literature integration PR, evaluate CI, and finish G01 before advertising its features as part of the stable release.
3. Implement G09–G12, including instruction hierarchy, task scope, permissions, local publication checks, durable context, independent review and a pilot issue. Add contribution/issue/PR templates, public release and scientific-validation requirements, repository description/topics and project automation. Confirm the settings from GitHub after applying them. Enable the branch ruleset once checks and the maintainer workflow have been demonstrated.
4. Build and test the v0.2.0 release candidate. Resolve P0 issues before publishing the version and closing the milestone.
5. Implement the self-update feature in v0.3.0 using U01–U04. In parallel, prepare the general modeling design issues for v0.4.0.

Review milestone risk and priorities at each iteration boundary. Track completed P0 issues, required CI pass rate, benchmark evidence/regressions, release upgrade success and issue throughput. Do not treat number of commits, agents or benchmark count alone as scientific progress.

## Official GitHub references

- [GitHub Free features](https://docs.github.com/en/get-started/learning-about-github/githubs-plans)
- [GitHub Projects and built-in automation](https://docs.github.com/en/issues/planning-and-tracking-with-projects/learning-about-projects/about-projects)
- [Project roadmap layout](https://docs.github.com/en/issues/planning-and-tracking-with-projects/customizing-views-in-your-project/customizing-the-roadmap-layout)
- [Repository rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets)
- [Actions billing and public repository runners](https://docs.github.com/en/actions/concepts/billing-and-usage)
- [Generated release notes](https://docs.github.com/en/repositories/releasing-projects-on-github/automatically-generated-release-notes)
- [Immutable releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)
- [GitHub security features](https://docs.github.com/en/code-security/getting-started/github-security-features)
