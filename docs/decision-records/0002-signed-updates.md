# 0002 — Signed desktop updates

Proposed for [U01](https://github.com/MrMalekfar/RAQS/issues/27), based on
v0.2.0 (6c5a67a). Owner review pending. Applies to Windows x64 distribution.

Use GitHub Releases and keyless Sigstore signing. Only the protected tag
release workflow gets OIDC permission. After installed smoke tests it writes
update.json from the tested RAQS-Setup.exe and canonical version, signs it
and verifies the bundle before publishing both files. The client verifies
the exact bytes with the shipped Sigstore production trust material offline.
Require issuer https://token.actions.githubusercontent.com and identity
`https://github.com/MrMalekfar/RAQS/.github/workflows/windows-installer.yml@refs/tags/v<VERSION>`.
A digest by itself cannot authenticate the publisher. Trust includes the
repository, workflow, tag controls, GitHub OIDC, Sigstore and the installed
runtime. This does not protect a compromised maintainer or local account.
A stale trust root can require a manually verified new installation.

Schema 1 requires exactly schema (integer 1), repository (MrMalekfar/RAQS),
version (without v), channel (stable or preview), platform (windows-x64),
asset (RAQS-Setup.exe), size (positive integer bytes up to 1 GiB), sha256
(64 lowercase hex characters) and commit (40 lowercase hex characters).
No remote path or command is executable. Derive URLs from the validated tag.
The release listing, notes and local last-check timestamp are advisory.
Reject missing bundles and mismatched versions, digests or asset identity.

Compare numeric major.minor.patch with SemVer prerelease precedence, no
leading zeroes in numeric identifiers and no build metadata. Stable is the
default. Preview also considers prereleases. Never auto-downgrade. Versions
through 0.2.0 require a manual upgrade to enter this channel. Test evidence
belongs in the linked PR. Revisit the platform field for other native builds.
