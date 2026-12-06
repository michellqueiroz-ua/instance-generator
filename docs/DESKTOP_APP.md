# REQreate desktop app

`reqreate app` opens a desktop window (Tkinter). For installation, startup
instructions, output locations and expected generation times, see the
[quick start](index.md#quick-start).

## What it does

- Forms instead of editing JSON files, with every setting explained in place
- A job queue for network downloads and instance generations, one at a time, with live logs
- An instance browser with CSV previews, a request map on OpenStreetMap tiles and a density heatmap
- Built-in documentation

Tkinter ships with Python from python.org and conda. Some Linux distributions
package it separately: `sudo apt install python3-tk` (Debian/Ubuntu) or
`sudo dnf install python3-tkinter` (Fedora).

## Usage

### New instance

1. Open **Networks** and download a network by place name or by providing a point and radius. Optionally include public transport fixed lines.
2. Open **New instance** and select a network that has already been built.
3. Set vehicle speed and other instance parameters, then click **Generate instance**.
4. Open **Queue** to monitor progress; generated files are saved automatically.
5. Open the results in **Instances**.

Network downloads and instance generation are separate operations. The instance form only lists networks already present in the working directory.
Networks can also be built from a terminal with `reqreate network "Maastricht, Netherlands"`.

### Networks

- Browse built networks with their last-modified date and folder size.
- Download a network by place name or around a longitude/latitude point and radius.
- Combine several places into one network area, e.g. the municipalities of a metropolitan area, by listing them under **Areas**, one per line. **Find place** shows matching OpenStreetMap places with their ids; an id such as `R12345` can be used as an area when a name is ambiguous or not found. From a terminal: `reqreate network "Copenhagen_metro" --area-file examples/areas/copenhagen_metro.txt`. The OSM boundaries used are saved in the network folder as `areas.json`.
- Bus stop locations are included with the built network.
- Clicking **Download network** adds a job; follow its progress on **Queue**.

### Queue

**Download network** and **Generate instance** confirm “Added to the queue
(position N)”. Jobs run automatically, oldest first, with only one running at a
time. Each runs the network or generate CLI in a
separate Python process in the app's working directory; a failed job does not
stop later jobs.

The **Queue** page refreshes every three seconds and shows each job's type,
network/config, status, creation time, duration, and exit code. The running job's
stdout and stderr appear in a live log below the table; select a finished job to
read its log.

- **Cancel** removes a queued job or stops a running job and its child processes
  (including on Windows). Partial output files are left in place.
- **Resume** starts pending work after an app restart. Previously running jobs
  are marked **interrupted**, not retried; queued jobs stay paused until Resume,
  including new submissions made while paused.
- **Clear finished** removes done, failed, cancelled, and interrupted job
  records, logs, and config snapshots. It does not delete generated outputs.

Jobs persist as JSON files in `queue/` under the app's working directory, with
per-job logs in `queue/logs/` and independent generation config snapshots in
`queue/configs/`. Statuses are **queued**, **running**, **done**, **failed**,
**cancelled**, and **interrupted**. Closing the window stops a running job, which then shows as **interrupted**
(the app asks first). Restart the app in the same directory to recover the
queue. One app process owns the queue; do not run multiple app processes
against the same working directory.

### Instances

- **Data**: counts of the network data (hospitals, bus stations, schools, zones, POIs; click a
  count to preview that file) and a preview of each CSV in `csv_format`, with **Save CSV as**.
- **Map**: origins (filled teal dots), destinations (open rings), origin-to-destination lines,
  and optionally bus stations and hospitals, on OpenStreetMap tiles. Scroll to zoom, drag to
  pan, click a marker for its details. Large instances show the first 2,000 requests.
- **Heatmap**: request density of origins, destinations or both as hexagonal bins, with
  **Save image** (PNG, PDF or SVG).
- **Files**: the files in `csv_format` and the other folders, **Export all files (ZIP)** and
  **Open folder**.

## Tips

- Start with default parameters for your first test
- Reduce number of requests (10-50) for faster generation
- Check logs if generation fails
