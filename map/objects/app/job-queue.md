---
type: object
cluster: app
universe: live
status: verified
verified: 2026-12-08 @ 0b74f1d
entity: REQreate/webapp/job_queue.py
description: Persistent single-worker queue running reqreate jobs as subprocesses
---

# Job queue

`JobQueue`: one worker thread per working directory that runs network and generate jobs one at a time as `python -m REQreate.cli` subprocesses.

## Why this shape

Generation can take hours, so it runs outside the window's thread. Jobs are JSON files on disk, so the list survives a restart, but work does not continue: closing the app stops the running subprocess (`close`, `job_queue.py:216-220`), the next start marks it `interrupted` and holds saved queued jobs paused until Resume (`:60-68`, `:149`).

## Shape

- One queue per directory: `get_job_queue` (`job_queue.py:34`).
- State on disk: `<working dir>/queue/*.json` and `queue/logs/` (`:53-55`).
- Commands: `[sys.executable, "-u", "-m", "REQreate.cli", type, ...]` (`:134-135`); `_child_env` (`:24`) makes the child import the same REQreate.
- API: `submit_network` (`:110`), `submit_generate` (`:115`), `cancel` (`:180`), `resume` (`:149`), `tail` (`:205`).

## Connected to

- **owned-by:** [desktop app](desktop-app.md)
- **joins:** [reqreate command](../config/cli.md)

## If you change this

- **Hits:** the Queue page and any change to CLI arguments.
- **Does not hit:** generation code.

## Surfaces

| Surface | Role |
|---|---|
| desktop app | write and read |
| disk `queue/` | state |

## See

- Source: `REQreate/webapp/job_queue.py`
