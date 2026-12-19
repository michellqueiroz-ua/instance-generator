"""Command line entry point: ``reqreate``.

``pip install "reqreate[app]"`` and then ``reqreate app`` opens the desktop
interface (Tkinter), with everything executing on the user's own machine.
OpenStreetMap downloads leave from their own IP rather than an address shared
with every other user of a hosting platform, which is what gets requests
refused by the public Overpass API.
"""

import argparse
import json
import os
import sys

from . import __version__

TKINTER_MISSING = (
    "The desktop app needs Tkinter, which this Python does not include.\n"
    "  Debian/Ubuntu: sudo apt install python3-tk\n"
    "  Fedora:        sudo dnf install python3-tkinter\n"
    "  macOS (Homebrew Python): brew install python-tk\n"
    "Python from python.org and conda already include it."
)
APP_MISSING = (
    "The desktop app's packages are not installed. Reinstall with the interface:\n"
    '    pip install "reqreate[app]"'
)


def _report(message):
    """Print message, or show it in a dialog when there is no console (pythonw)."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)
        return
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("REQreate", message, parent=root)
        root.destroy()
    except Exception:
        pass


def _run_app(args):
    try:
        import tkinter
    except ImportError:
        _report(TKINTER_MISSING)
        return 1
    try:
        from .webapp.app import main as run_desktop_app
    except ImportError as error:
        _report(f"{APP_MISSING}\n({error})")
        return 1
    try:
        return run_desktop_app()
    except tkinter.TclError as error:
        # Usually no display, such as over SSH without X forwarding.
        _report(f"Could not open the REQreate window: {error}")
        return 1


def _run_generate(args):
    from .input_json import input_json

    config_path = os.path.abspath(args.config)
    if os.path.isdir(config_path):
        configs = sorted(
            os.path.join(config_path, filename)
            for filename in os.listdir(config_path)
            if filename.endswith(".json") and not filename.startswith("._")
        )
    else:
        configs = [config_path]

    succeeded = 0
    failed = []
    skipped = 0
    for config in configs:
        try:
            if args.skip_existing:
                with open(config, encoding="utf-8") as config_file:
                    data = json.load(config_file)
                network = data.get("network")
                if isinstance(network, str):
                    output_name = os.path.basename(config).replace(".json", "") + "_1.csv"
                    output_path = os.path.join(
                        os.getcwd(), network, "csv_format", args.output or "", output_name
                    )
                    if os.path.isfile(output_path):
                        skipped += 1
                        continue

            directory = os.path.dirname(config)
            input_json(directory + os.sep, os.path.basename(config), args.output or "")
            succeeded += 1
        except Exception as error:
            if not args.continue_on_error:
                raise
            failed.append(config)
            print(f"Failed to generate {config}: {error}", file=sys.stderr)

    if args.continue_on_error:
        print(
            f"Generation summary: {succeeded} succeeded, {len(failed)} failed, "
            f"{skipped} skipped."
        )
        if failed:
            print("Failed configs:")
            for config in failed:
                print(f"  {config}")
            return 1
    return 0


def _run_network(args):
    if (args.point is None) != (args.dist is None):
        args.parser.error("--point and --dist must be provided together")

    from .retrieve_network import PlaceNotFoundError, build_network

    areas = list(args.area or [])
    for path in args.area_file or []:
        with open(path, encoding="utf-8") as file:
            areas += [line.strip() for line in file if line.strip() and not line.lstrip().startswith("#")]

    try:
        build_network(
            args.place,
            point=tuple(args.point) if args.point is not None else None,
            dist=args.dist,
            get_fixed_lines=args.fixed_lines,
            exclude_places=args.exclude,
            areas=areas or None,
            walk_model=args.walk_model,
        )
    except PlaceNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="reqreate",
        description="Generate on-demand transportation instances from real OpenStreetMap networks.",
    )
    parser.add_argument("--version", action="version", version=f"reqreate {__version__}")
    sub = parser.add_subparsers(dest="command")

    app = sub.add_parser("app", help="open the desktop interface (runs locally)")
    # Kept so desktop shortcuts made by older installers (reqreate app --window) still work.
    app.add_argument("--window", action="store_true", help=argparse.SUPPRESS)
    app.set_defaults(func=_run_app)

    gen = sub.add_parser("generate", help="generate instances from JSON configuration files")
    gen.add_argument("config", help="path to a JSON configuration file or a folder of files")
    gen.add_argument("-o", "--output", help="folder name to save the instance under")
    gen.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip configurations whose output already exists",
    )
    gen.add_argument(
        "--continue-on-error",
        action="store_true",
        help="continue after a configuration fails and summarize results",
    )
    gen.set_defaults(func=_run_generate)

    network = sub.add_parser("network", help="download and build a network")
    network.add_argument(
        "place", help="network folder name; also the place searched in OpenStreetMap unless --area is given",
    )
    network.add_argument(
        "--area", action="append", metavar="PLACE",
        help="place name or OSM id such as R12345 included in the network area (repeatable)",
    )
    network.add_argument(
        "--area-file", action="append", metavar="FILE",
        help="text file with one --area per line; '#' starts a comment line (repeatable)",
    )
    network.add_argument(
        "--point", nargs=2, type=float, metavar=("LON", "LAT"),
        help="build around a longitude/latitude point instead of a place boundary",
    )
    network.add_argument(
        "--dist", type=float, help="radius in meters; required with --point",
    )
    network.add_argument(
        "--fixed-lines", choices=("osm", "deconet"),
        help="include public transport fixed lines",
    )
    network.add_argument(
        "--exclude", action="append", metavar="PLACE",
        help="place name cut out of the network area (repeatable), e.g. an island of a region",
    )
    network.add_argument(
        "--walk-model", choices=("graph", "formula"), default="graph",
        help="formula skips the OSM walk network; instances then need \"walk_model\": \"formula\"",
    )
    network.set_defaults(func=_run_network, parser=network)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        # Bare `reqreate` is most likely someone wanting the interface.
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    # Queued work must not start until the owner has persisted its process identity.
    if os.environ.pop("_REQREATE_QUEUE_GATE", None) == "1":
        if sys.stdin.buffer.read(1) != b"\x01":
            sys.exit(1)
    sys.exit(main())
