# Experiment operations

Canonical shared registry for both repositories: [test-register.json](https://github.com/Fede-8799/DecipherUnsegmented/blob/main/test-register.json). Read it from the current main branch before any experiment-related operation, even when working on another branch or repository.

1. Reconcile registry entries with live GitHub Actions jobs, run attempts, logs and available checkpoints. Update the registry before changing workflows, launching, stopping, retrying, or reporting experiment status. When evidence is unavailable, mark uncertainty rather than guessing.
2. Keep stable IDs; a retry or resume is the same ID. Match repository, run ID, job selector, branch/commit, configuration and checkpoint. Do not duplicate a running or queued equivalent job. A job awaiting a workflow dependency is not a failure.
3. Only recover existing, explicitly authorized tests. Diagnose the cause, apply minimal reversible technical fixes and resume from a verified compatible checkpoint; never change scientific configuration or acceptance gates without authorization. Preserve evidence, splits and checkpoints. Do not rerun completed, explicitly stopped, or superseded tests; ambiguous cancellations require review.
4. Record real results and new run IDs immediately after actions. Use optimistic concurrency (read latest file/commit, merge changes by ID, compare-and-swap; on conflict reread and reconcile). Never overwrite another operator's updates. Do not claim completion until required target evidence is verified.
5. Public repository: store only operational facts already public through existing GitHub Actions runs. No unpublished research roadmaps, future experiments, personal information, credentials, private instructions or confidential hypotheses. Do not create new IDs for unlaunched plans in the public register.
6. Keep scientific and architecture IDs separate. Operational support jobs are linked to their parent, not new scientific tests.
