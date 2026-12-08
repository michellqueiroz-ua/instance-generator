---
type: object
cluster: config
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/cli.py
description: The reqreate command: app, generate (file or folder), network
---

# reqreate command

`reqreate`, the console script (`pyproject.toml` `[project.scripts]`), with three subcommands.

## Why this shape

One command for people, the desktop app's job queue and CI, so all three run generation the same way.

## Shape

- `app` opens the desktop app (`cli.py:46`, parser `:152`).
- `generate <config|folder>` with `-o`, `--skip-existing`, `--continue-on-error` calls `input_json` per file (`:65-115`).
- `network <place>` with `--point/--dist`, `--fixed-lines`, `--exclude`, `--area`, `--area-file` calls `build_network` (`:118-141`).

## Connected to

- **joins:** [job queue](../app/job-queue.md) (runs `python -m REQreate.cli`), smoke-test workflow
- **looks-like-but-is-not:** [HPC entry points](hpc-entry-points.md)

## If you change this

- **Hits:** the job queue's command line (`job_queue.py:134`), `.github/workflows/smoke-test.yml`, README usage.
- **Does not hit:** the generator internals.

## Surfaces

| Surface | Role |
|---|---|
| people, job queue, CI | run it |

## See

- Source: `REQreate/cli.py`
