---
type: process
status: verified
verified: 2026-12-09 @ 5ec87df
consumes: [../objects/app/app-core.md]
produces: [../objects/app/job-queue.md]
description: desktop app queues a job that runs reqreate generate
---

# Run from the app

The desktop app turns a form into a config and queues a CLI run for it.

## Input → Movement → Output

Input is the New instance (or Networks) form. The app builds and saves a config, then the job queue runs `python -m REQreate.cli generate` (or `network`) in a subprocess. Output is the same files a CLI run makes, plus a job JSON and log in `queue/`.

## Why this shape

Running through the CLI in a subprocess keeps the window responsive and guarantees the app and the CLI produce the same output. Job records persist on disk, but closing the app stops a running job; after a restart it shows as interrupted and queued jobs wait for Resume (`REQreate/webapp/job_queue.py:60-68`).

## Steps

1. Form to config: `build_instance_config` (`REQreate/webapp/app.py:531`, `REQreate/webapp/core.py:112`), saved under `examples/webapp_instances/`.
2. Submit: `submit_generate` / `submit_network` (`app.py:539`, `:655`; `REQreate/webapp/job_queue.py:110-115`).
3. Worker runs `[python, -u, -m, REQreate.cli, type, ...]` (`job_queue.py:134-135`, `:246`).
4. Queue page shows status and log tail (`app.py:737`, `job_queue.py:205`).

## If you change this

- **Hits:** CLI arguments (the queue builds them), the Queue page.
- **Does not hit:** generation internals.

## Surfaces

| Surface | Role |
|---|---|
| people | use the app |

## See

- Objects: [desktop app](../objects/app/desktop-app.md), [job queue](../objects/app/job-queue.md), [app core](../objects/app/app-core.md), [reqreate command](../objects/config/cli.md)
- Source: `REQreate/webapp/job_queue.py`
