# Publication and verification

The prepared repository is on branch `main`. The initial commit includes source code, tests,
dependencies, measured results and model manifests. Model binaries and review datasets
are generated or acquired locally using the README. Confirm that the team has permission
to publish the inherited project code, and agree on licensing terms before granting reuse rights.

1. Create an empty GitHub repository under the publishing account. Choose **Public** if
   publishing for signed-out access. Leave GitHub's README, ignore file and license initializers unchecked.
2. From the prepared repository, confirm `git status --short` is clean.
3. Copy the actual HTTPS clone URL. Run `git remote add origin YOUR_ACTUAL_CLONE_URL`.
4. Authenticate through Git Credential Manager if prompted and run `git push -u origin main`.
5. Open the repository URL in a signed-out browser. Confirm that the README and source
   tree are visible, and record the URL and tested commit in the report.

The repository excludes raw and cleaned reviews because redistribution clearance for
the complete upstream material was not established. See [Dataset card](dataset_card.md)
for provenance and links. Review model and dataset rights separately before publishing
any binary or dataset as a GitHub release asset.
