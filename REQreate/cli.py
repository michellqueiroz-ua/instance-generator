"""Command line entry point: ``reqreate``.

The point of this is that someone can ``pip install reqreate`` and then run
``reqreate app`` to get the web interface in their browser, with everything
executing on their own machine. That avoids depending on a hosted deployment,
and it means OpenStreetMap downloads leave from their own IP rather than an
address shared with every other user of a hosting platform -- which is what
gets requests refused by the public Overpass API.
"""

import argparse
import html
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import __version__
from .webapp.theme import theme_flags

APP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp", "app.py")

_PAGE = ('<html><body style="font-family:\'IBM Plex Sans\',system-ui,sans-serif;display:flex;'
         'flex-direction:column;align-items:center;justify-content:center;height:90vh;'
         'margin:0;background:#fafafa;color:#171717">{}</body></html>')
LOADING_HTML = _PAGE.format(
    "<h2 style=\"font-weight:500\">Starting REQreate&hellip;</h2>"
    "<p style=\"color:#525252\">This takes a few seconds, longer the first time.</p>")
ERROR_HTML = _PAGE.format(
    "<h2 style=\"font-weight:500\">REQreate could not start</h2><p>{error}</p>"
    "<p style=\"color:#525252\">Details are in {log}</p>")


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_health(url, proc=None, timeout=60):
    health_url = f"{url.rstrip('/')}/_stcore/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"Streamlit server process exited unexpectedly with code {proc.returncode}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(0.1)
    raise TimeoutError(
        f"Streamlit server did not become healthy within {timeout} seconds at {health_url}"
    )


def _terminate_process(proc):
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except Exception:
            pass


def _run_browser_app(args):
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.exit(
            "Streamlit is not installed. Reinstall with the web interface:\n"
            "    pip install 'reqreate[app]'"
        )

    # Streamlit is driven through its own CLI, which reads sys.argv.
    port = args.port if getattr(args, "port", None) is not None else 8501
    argv = [
        "streamlit", "run", APP_PATH,
        "--server.port", str(port),
        "--server.address", args.address,
        *theme_flags(),
    ]
    if getattr(args, "no_browser", False):
        argv += ["--server.headless", "true"]
    sys.argv = argv
    sys.exit(stcli.main())


def _run_window_app(args):
    try:
        import webview
    except ImportError:
        print('Install with pip install "reqreate[app,desktop]"')
        return _run_browser_app(args)

    port = args.port if getattr(args, "port", None) is not None else _find_free_port()
    host = args.address if args.address not in ("0.0.0.0", "") else "localhost"
    url = f"http://{host}:{port}"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        APP_PATH,
        "--server.port",
        str(port),
        "--server.address",
        args.address,
        "--server.headless",
        "true",
        *theme_flags(),
    ]

    # The server writes to a log file, not a console: the desktop launcher runs without one.
    log_path = os.path.abspath("reqreate-app.log")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    fallback = False
    failed = []
    try:
        try:
            # The window opens at once with a loading page and switches to the app when the server is up.
            window = webview.create_window("REQreate", html=LOADING_HTML, width=1280, height=900)

            def load_app():
                try:
                    _wait_for_health(url, proc)
                    window.load_url(url)
                except Exception as exc:
                    failed.append(exc)
                    window.load_html(ERROR_HTML.format(error=html.escape(str(exc)), log=html.escape(log_path)))

            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.start(load_app)
            return 1 if failed else 0
        except Exception as exc:
            fallback = True
            print(f"Could not open desktop window: {exc}\nFalling back to browser.")
    finally:
        _terminate_process(proc)
        log.close()

    if fallback:
        return _run_browser_app(args)


def _run_app(args):
    if getattr(args, "window", False):
        return _run_window_app(args)
    return _run_browser_app(args)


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

    app = sub.add_parser("app", help="open the web interface in a browser (runs locally)")
    app.add_argument("--port", type=int, default=None, help="port to serve on (default: 8501)")
    app.add_argument(
        "--window",
        action="store_true",
        help="open the web interface in a native desktop window",
    )
    app.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    app.add_argument(
        "--address", default="localhost",
        help="interface to bind to (default: localhost; use 0.0.0.0 to serve on a network)",
    )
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
