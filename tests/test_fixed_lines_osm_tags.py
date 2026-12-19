"""get_fixed_lines_osm must ask OSM for bus, subway and tram routes."""
from REQreate import fixed_lines


def test_requests_all_route_types(tmp_path, monkeypatch):
    seen = {}

    def fake_features(polygon, tags):
        seen.update(tags)
        raise RuntimeError("stop after the query")

    monkeypatch.setattr(fixed_lines.ox, "features_from_polygon", fake_features)
    try:
        fixed_lines.get_fixed_lines_osm(None, None, None, str(tmp_path), "x")
    except RuntimeError:
        pass
    assert sorted(seen["route"]) == ["bus", "subway", "tram"]
