# Working on Latent Response Cartography

## Resume

1. Read the root README and the report and methods for the experiment in scope.
2. Check `git status --short --branch`, the current commit, and `python3 tools/verify.py`. Preserve unrelated changes.
3. For an existing local task, read `.agent/HANDOFF.md` if present. Treat any local planning notes as tentative. Resolve discrepancies against the cited Git commit and evidence files.

## Research record

- Keep the reviewed code, protocol, data needed for claims, and limitations together on GitHub. Reference a commit and file path when describing a result.
- Treat the LRC-00 observations as an archive. Run new measurements in `runs/`. Publish follow-ups under a distinct experiment ID with the parent commit, checkpoint hashes, seeds, conditions, outcome metrics and controls.
- Distinguish exploration from confirmation. Record selection decisions before a held-out test. Report failed controls, exclusions, precision and the denominator of every rate.
- Compare distribution shifts, top-token changes and task behavior separately. A participation ratio measures variance concentration. Calling a state an attractor requires an update rule and dynamical evidence.
- A correction to an archived claim needs a documented reason and a reproducible check. Preserve the earlier version in history.

## Handoff

Use a separate worktree for an active experiment. Keep local handoffs, private links, caches and unfinished runs untracked. Record the base commit, completed checks, open question and next action in the local handoff. Inspect the staged diff for private material and weights before committing. A new clone should be able to verify every published claim without private notes.
