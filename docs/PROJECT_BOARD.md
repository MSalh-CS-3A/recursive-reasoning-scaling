# GitHub Projects board setup

The connector cannot create organization-level Projects. Use GitHub CLI locally with your own authenticated account and organization permission. Do not paste credentials into chat or commit tokens.

From the repo root:
```bash
gh auth status
gh auth refresh -h github.com -s project
python scripts/setup_project.py
```

The script finds or creates a private organization project named Recursive Reasoning Scaling, links the repository, imports issues #1–14, creates Start date, Target date, Priority and Workstream fields, and fills their values. It preserves existing status/assignees and reuses an existing exact-name project. Re-running resets planned dates/priorities to the initial roadmap. If more than one exact-name project exists, it stops. An organization may require additional permissions. The script has not been run against the live organization.

Open the printed project URL, create a Board view grouped by Status and a Roadmap view using Start date and Target date. Group or filter by Workstream (Foundation, Research A, Research B, Joint research); agree owners in #14 before assigning. Views are manual because the CLI does not expose creating these views directly.

Manual alternative: https://github.com/orgs/MSalh-CS-3A/projects → New project → Board → Add items from the repository. Add date fields and use the Roadmap view.
