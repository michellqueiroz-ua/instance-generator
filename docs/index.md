# REQreate 🚌

REQreate generates instances for on-demand transportation problems, such as the
Dial-a-Ride Problem (DARP) and On-demand Bus Routing Problem (ODBRP). It uses
real-world street networks from OpenStreetMap and can be configured for a range
of transportation problems.

## Installation

Requires **Python 3.11 or newer**.

```bash
pip install "reqreate[app]"
```

Check that the command is available:

```bash
reqreate --version
```

## Quick start

Run the desktop app from an empty folder so generated files are kept together:

```bash
mkdir my-instances
cd my-instances
reqreate app
```

In the REQreate window, download a network on **Networks**, then choose a problem
type, the network and the number of requests on **New instance** and click
**Generate instance**. Start with around 20
requests when trying a new city. Generation can take hours for a large city
because processing the street network is the most time-consuming step.

For more details, see the [desktop app guide](DESKTOP_APP.md) and the guide to
[travel-time matrices](TRAVEL_TIME_MATRICES.md).
