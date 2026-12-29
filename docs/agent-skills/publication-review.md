# Publication review playbook

Inputs: issue scope, isolated checkout, destination branch, public-path
policy and review authorization for protected contracts.

1. Inspect Git status and explicitly stage classified public paths for the
   associated issue.
2. Inspect staged/outgoing paths and content. Run the publication guard for
   the index and outgoing commit range. Use issue patterns and a review
   reference where necessary.
3. Resolve rejected files before commit or push. Never use a later deletion
   as justification for publishing an earlier unauthorized commit.
4. Inspect the final diff, references and evidence; ensure personal research,
   credential data and tool-specific local settings stay outside publication.
5. Submit a draft PR with actual check results. The repository owner records
   the protected-change review marker containing the exact head SHA and
   grants the label after reviewing applicable assumptions, scope and evidence.

Completion: the outbound commit range is checked, public contents are reviewed
and the linked PR has the required CI and acceptance evidence.
