"""Tests for elevation tile download orchestration."""

from pathlib import Path

import pytest

from storm_water_management import elevation_download
from storm_water_management.elevation_download import (
    COLLECTION,
    bbox_for_radius,
    download_elevation_tiles,
)

CENTER_LON = 17.0778
CENTER_LAT = 59.6356
RADIUS_KM = 5.0


@pytest.fixture
def fake_stac(monkeypatch, tmp_path):
    """Record STAC searches and tile downloads without network access."""
    calls = {"searches": [], "downloads": []}

    def fake_find_tiles(bbox, collection):
        calls["searches"].append((tuple(bbox), collection))
        item_id = f"{collection}-tile"
        return [
            {
                "id": item_id,
                "assets": {
                    "data": {"href": f"https://lantmateriet.se/files/{item_id}.tif"}
                },
            }
        ]

    def fake_download_tile(href, output_dir, auth_header):
        calls["downloads"].append((href, output_dir, auth_header))
        path = output_dir / Path(href).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake")
        return path

    monkeypatch.setattr(elevation_download, "find_tiles", fake_find_tiles)
    monkeypatch.setattr(elevation_download, "download_tile", fake_download_tile)
    return calls


def test_bbox_for_radius_validates_center():
    """A non-finite or out-of-range center is rejected."""
    with pytest.raises(ValueError, match="Center longitude"):
        bbox_for_radius(1.0, float("nan"), 0.0)
    with pytest.raises(ValueError, match="Center latitude"):
        bbox_for_radius(1.0, 0.0, 95.0)
    with pytest.raises(ValueError, match="radius"):
        bbox_for_radius(0.0, 0.0, 0.0)


def test_download_elevation_tiles_resolves_bbox_from_center(fake_stac):
    """The radius-based bbox is used for the STAC search and the output dir."""
    downloaded = download_elevation_tiles(
        name="Enköping",
        center_lon=CENTER_LON,
        center_lat=CENTER_LAT,
        radius_km=RADIUS_KM,
        output_dir=Path("unused"),
        collection=COLLECTION,
        auth_header="Basic test",
    )
    expected_bbox = bbox_for_radius(RADIUS_KM, CENTER_LON, CENTER_LAT)
    assert fake_stac["searches"] == [(expected_bbox, COLLECTION)]
    assert len(downloaded) == 1
    _, output_dir, auth_header = fake_stac["downloads"][0]
    assert output_dir == Path("unused")
    assert auth_header == "Basic test"


def test_download_elevation_tiles_requires_center_or_bbox():
    """A location without center coordinates and bbox is rejected."""
    with pytest.raises(ValueError, match="either bbox or both"):
        download_elevation_tiles(name="Enköping", auth_header="Basic test")
