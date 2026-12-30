# Updating RAQS for Windows x64

Open Help → About RAQS to see the running version. Users on v0.2.0 or
earlier must first download a newer installer from
[GitHub Releases](https://github.com/MrMalekfar/RAQS/releases).
Compare Get-FileHash on the installer with SHA256SUMS.txt. Confirm the
repository and release before launching Setup. Keep the existing install
location and store profiles and results separately under Documents.

## Check for a release

Help → Check for Updates contacts GitHub. By default checks are manual and
stable only. Include preview releases to consider newer prereleases too.
The optional daily check stores preferences and the last successful check
time in local Qt settings. It checks at startup and once per hour when due.
No profile or result data is sent. Network failures leave local work usable.
The newest eligible version among the latest 100 releases is offered.
Release notes are plain text from GitHub. Read them before upgrading.

## Install and recover

Save edits and finish calculations and result verification. Choose Download
and install. Only a verified file reaches the confirmation prompt. Declining
discards it. Cancel during transfer, or retry after a network failure.
RAQS waits for Setup and closes on success. A failed or cancelled Setup
returns to the current session. If a security check fails, retry discovery
and check the official release. Avoid running partial files.

The installer keeps versioned subdirectories. To restore the previous Start
menu shortcut, close the workbench, run that version's verified installer
again in the same location, then check About and reopen a saved result.
Do not uninstall the shared application to switch versions. Back up profiles
before editing them with a newer version.

## Release verification

See the [manifest and trust contract](decision-records/0002-signed-updates.md).
For a manual signature check with the pinned Sigstore CLI, download update.json
and update.sigstore.json from the same release and replace VERSION in this command
with the tag without its leading v.

```text
python -m sigstore verify identity --offline --bundle update.sigstore.json --cert-identity https://github.com/MrMalekfar/RAQS/.github/workflows/windows-installer.yml@refs/tags/vVERSION --cert-oidc-issuer https://token.actions.githubusercontent.com update.json
```

Compare the installer size and SHA-256 with the authenticated manifest.
The Windows installer workflow checks upgrades from v0.2.0 and v0.3.0,
including failure recovery and rollback, before signing. Installed runtime
checks include the Jing theoretical benchmark. The Pages workflow publishes the matching
handbook only for published stable tags. Enable GitHub Actions as the Pages
source and allow protected stable tags in the github-pages environment.
