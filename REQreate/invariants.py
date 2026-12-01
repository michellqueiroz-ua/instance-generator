"""Deterministic invariant validation for generated REQreate / H-ODBRP instances."""

import csv
import json
import math

LIST_COLUMNS = (
    "origin",
    "destination",
    "stops_orgn",
    "stops_orgn_walking_distance",
    "stops_dest",
    "stops_dest_walking_distance",
)


def _parse_request_value(key, value):
    """Parse one CSV cell value into native Python types while keeping NaN/Inf detectable."""
    if isinstance(value, (int, float, list, tuple)):
        return value
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text == "":
        return text
    if key in LIST_COLUMNS or (text.startswith("[") and text.endswith("]")):
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            return value
    try:
        num = float(text)
    except ValueError:
        return value
    if math.isfinite(num) and num.is_integer() and "." not in text and "e" not in text.lower():
        return int(num)
    return num


def _to_finite_number(val):
    """Return float(val) if numeric and finite; None if non-numeric; raise ValueError if NaN/Inf."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        if not math.isfinite(num):
            raise ValueError(f"non-finite numeric value: {val!r}")
        return num
    if isinstance(val, str):
        text = val.strip().lower()
        if text in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            raise ValueError(f"non-finite string value: {val!r}")
    return None


def _parse_stop_list(raw):
    """Return a list of integer stop IDs, or None if malformed."""
    if not isinstance(raw, (list, tuple)):
        return None
    stops = []
    for item in raw:
        if isinstance(item, bool):
            return None
        if isinstance(item, int):
            stops.append(item)
        elif isinstance(item, float):
            if not math.isfinite(item) or not item.is_integer():
                return None
            stops.append(int(item))
        else:
            return None
    return stops


def _check_finite_fields(request, reqid, violations):
    """Append a finite_values violation for any NaN/Inf in scalars or list items."""
    for key, val in request.items():
        if isinstance(val, (list, tuple)):
            for idx, item in enumerate(val):
                try:
                    _to_finite_number(item)
                except ValueError as exc:
                    violations.append({
                        "reqid": reqid,
                        "invariant": "finite_values",
                        "detail": f"{key}[{idx}]: {exc}",
                    })
        else:
            try:
                _to_finite_number(val)
            except ValueError as exc:
                violations.append({
                    "reqid": reqid,
                    "invariant": "finite_values",
                    "detail": f"{key}: {exc}",
                })


def validate_request_invariants(requests, station_time=None, require_disjoint_stops=True):
    """Check time-window, stop-set, and finite-value invariants on generated requests.

    Returns a list of violation dicts ``{"reqid", "invariant", "detail"}``.
    """
    violations = []
    for idx, request in enumerate(requests):
        if not isinstance(request, dict):
            violations.append({
                "reqid": idx,
                "invariant": "request_type",
                "detail": f"Expected dict, got {type(request).__name__}",
            })
            continue

        reqid = request.get("reqid", idx)
        _check_finite_fields(request, reqid, violations)

        try:
            ed = _to_finite_number(request.get("earliest_departure"))
        except ValueError:
            ed = None
        try:
            ld = _to_finite_number(request.get("latest_departure"))
        except ValueError:
            ld = None
        try:
            la = _to_finite_number(request.get("latest_arrival"))
        except ValueError:
            la = None
        try:
            dtt = _to_finite_number(request.get("direct_travel_time"))
        except ValueError:
            dtt = None

        if ed is not None and ld is not None and ed > ld:
            violations.append({
                "reqid": reqid,
                "invariant": "tw_departure_order",
                "detail": f"earliest_departure ({ed}) > latest_departure ({ld})",
            })

        if ld is not None and la is not None and ld > la:
            violations.append({
                "reqid": reqid,
                "invariant": "tw_departure_arrival_order",
                "detail": f"latest_departure ({ld}) > latest_arrival ({la})",
            })

        if ed is not None and dtt is not None and la is not None and la < ed + dtt:
            violations.append({
                "reqid": reqid,
                "invariant": "tw_direct_travel_time",
                "detail": f"latest_arrival ({la}) < earliest_departure + direct_travel_time ({ed + dtt})",
            })

        has_stop_keys = ("stops_orgn" in request) or ("stops_dest" in request)
        so = _parse_stop_list(request.get("stops_orgn")) if "stops_orgn" in request else None
        sd = _parse_stop_list(request.get("stops_dest")) if "stops_dest" in request else None

        if has_stop_keys:
            if not so or not sd:
                violations.append({
                    "reqid": reqid,
                    "invariant": "non_empty_stops",
                    "detail": f"stops_orgn={request.get('stops_orgn')!r}, stops_dest={request.get('stops_dest')!r}",
                })

        if require_disjoint_stops and so and sd:
            overlap = sorted(set(so) & set(sd))
            if overlap:
                violations.append({
                    "reqid": reqid,
                    "invariant": "disjoint_stops",
                    "detail": f"stops_orgn and stops_dest overlap: {overlap}",
                })

        if station_time is not None and so and sd and ed is not None and la is not None:
            best = station_time(so, sd)
            if best is None:
                violations.append({
                    "reqid": reqid,
                    "invariant": "tw_station_servable",
                    "detail": "no reachable station pair between stops_orgn and stops_dest",
                })
            elif ed + max(1, int(best)) > la:
                violations.append({
                    "reqid": reqid,
                    "invariant": "tw_station_servable",
                    "detail": f"earliest_departure + max(1, best) ({ed + max(1, int(best))}) > latest_arrival ({la})",
                })

    return violations


def load_requests_from_json(json_path):
    """Load request dicts in sorted key order from a REQreate instance JSON file."""
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    raw = payload.get("requests", {})
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, dict):
        def _sort_key(item):
            try:
                return (0, int(item[0]))
            except (TypeError, ValueError):
                return (1, str(item[0]))
        return [val for _, val in sorted(raw.items(), key=_sort_key)]
    raise ValueError(f"Unsupported 'requests' container in {json_path}: {type(raw).__name__}")


def load_requests_from_csv(csv_path):
    """Load request dicts from a REQreate instance CSV file."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    requests = []
    for row in rows:
        row.pop("", None)
        requests.append({k: _parse_request_value(k, v) for k, v in row.items()})
    return requests


def validate_instance_json(json_path, station_time=None, require_disjoint_stops=True):
    """Validate invariants on a REQreate instance JSON file."""
    return validate_request_invariants(
        load_requests_from_json(json_path),
        station_time=station_time,
        require_disjoint_stops=require_disjoint_stops,
    )


def validate_instance_csv(csv_path, station_time=None, require_disjoint_stops=True):
    """Validate invariants on a REQreate instance CSV file."""
    return validate_request_invariants(
        load_requests_from_csv(csv_path),
        station_time=station_time,
        require_disjoint_stops=require_disjoint_stops,
    )


def assert_instance_invariants(requests, station_time=None, require_disjoint_stops=True):
    """Raise ValueError with a concise summary if any request invariant is violated."""
    violations = validate_request_invariants(
        requests,
        station_time=station_time,
        require_disjoint_stops=require_disjoint_stops,
    )
    if violations:
        preview = "; ".join(
            f"reqid={v['reqid']} [{v['invariant']}] {v['detail']}"
            for v in violations[:5]
        )
        suffix = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        raise ValueError(f"Instance invariant check failed ({len(violations)} violations): {preview}{suffix}")
