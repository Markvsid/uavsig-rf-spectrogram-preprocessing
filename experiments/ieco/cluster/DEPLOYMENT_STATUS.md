# Deployment status — November 6, 2026

Personal root: `/mnt/pixstor/data/mvsx6x/uavsig_ieco`.

- Download/setup job: `19578960`, running; verifies 96 files totaling 32.17 GB.
- Preparation job: `19579381`, waits for successful downloads, then prepares caches, calibrates development-only controls, and runs the real-data smoke test.
- Cluster validation job: `19579146`, completed successfully: eight tests and a 32-call synthetic IECO run; package imports confirmed inside the dedicated environment.
- Superseded preparation job `19579040` was cancelled while pending and replaced with the current script, which creates `READY.txt` only after successful real-data validation. No unrelated jobs were cancelled or changed.

Downloads and preparation continue automatically after this chat turn. No production search array has been submitted. A failed stage blocks dependent work and leaves logs for inspection. Search launchers require `READY.txt`.

Read-only status command:

```bash
ssh hellbender 'cd ~/data/uavsig_ieco/code; env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 ../environment/venv/bin/python -m experiments.ieco.cluster.status'
```

The job states above are a deployment snapshot; use the status command for live progress. See [setup instructions](README.md) for production array commands after readiness.
