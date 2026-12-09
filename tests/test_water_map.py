"""Tests for map download, water-surface extraction, and elevation masking."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from storm_water_management import water_map
from storm_water_management.water_map import (
    FALLBACK_NODATA,
    WATER_OBJECT_TYPES,
    load_water_surfaces,
    mask_water_in_elevation,
    mask_water_in_tiles,
    write_water_for_area,
)

CENTER_LON = 17.0778
CENTER_LAT = 59.6356

LAKE = Polygon([(16.9, 59.5), (17.3, 59.5), (17.3, 59.7), (16.9, 59.7)])
LAND = Polygon([(16.9, 59.5), (17.3, 59.5), (17.3, 59.7), (16.9, 59.7)])


@pytest.fixture
def map_order(tmp_path):
    """Mimic a downloaded Topografi order: a GPKG with water and land rows."""
    order_path = tmp_path / "order"
    order_path.mkdir()
    gpd.GeoDataFrame(
        {"objekttyp": ["Sjö"]},
        geometry=[LAKE],
        crs="EPSG:4326",
    ).to_file(order_path / "topografi_50.gpkg", layer="mark", driver="GPKG")
    gpd.GeoDataFrame(
        {"objekttyp": ["Skog"]},
        geometry=[LAND],
        crs="EPSG:4326",
    ).to_file(order_path / "topografi_50.gpkg", layer="skog", driver="GPKG")
    return order_path


@pytest.fixture
def elevation_tile(tmp_path):
    """Create a small float32 elevation raster covering the lake."""
    data = np.tile(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), (4, 1))
    tile_path = tmp_path / "dem.tif"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(16.9, 59.7, 0.1, 0.05),
        nodata=None,
    ) as destination:
        destination.write(data, 1)
    return tile_path


def test_download_map_order_uses_lantmateriet_class(tmp_path, monkeypatch):
    """The order download runs through lantmateriet.api.Lantmateriet."""
    monkeypatch.setenv("LANTMATERIET_API_TOKEN", "fake-token")
    from lantmateriet import api

    recorded = {}

    class FakeLantmateriet:
        def __init__(self, order_id, save_path):
            recorded["order_id"] = order_id
            recorded["save_path"] = save_path
            self.files = ["map.gpkg"]

        @property
        def available_files(self):
            return self.files

        def download(self, file):
            recorded["downloaded"] = file

    monkeypatch.setattr(api, "Lantmateriet", FakeLantmateriet)
    water_map.download_map_order("order-123", tmp_path / "order")

    assert recorded["order_id"] == "order-123"
    assert recorded["downloaded"] == "map.gpkg"


def test_load_water_surfaces_reads_gpkg_layers(map_order):
    """Water object types are loaded from GPKG layers, in EPSG:4326."""
    water = load_water_surfaces(map_order)
    assert len(water) == 1
    assert water["objekttyp"].tolist() == ["Sjö"]
    assert water.crs.to_epsg() == 4326


def test_load_water_surfaces_empty(tmp_path):
    """A map without water surfaces returns an empty frame."""
    water = load_water_surfaces(tmp_path)
    assert water.empty
    assert water.crs.to_epsg() == 4326


def test_write_water_for_area_clips_to_study_area(map_order, tmp_path):
    """Water surfaces are clipped to the same bbox as the elevation tiles."""
    clipped = write_water_for_area(
        name="Enköping",
        source_path=map_order,
        center_lon=CENTER_LON,
        center_lat=CENTER_LAT,
        radius_km=5.0,
        output_dir=tmp_path,
        output_format="GeoJSON",
    )
    assert not clipped.empty
    assert set(clipped["objekttyp"]) <= WATER_OBJECT_TYPES

    from storm_water_management.elevation_download import bbox_for_radius

    min_lon, min_lat, max_lon, max_lat = bbox_for_radius(5.0, CENTER_LON, CENTER_LAT)
    bounds = clipped.total_bounds
    assert bounds[0] >= min_lon - 1e-9
    assert bounds[1] >= min_lat - 1e-9
    assert bounds[2] <= max_lon + 1e-9
    assert bounds[3] <= max_lat + 1e-9

    output_path = tmp_path / "water_surfaces.geojson"
    assert output_path.is_file()
    saved = gpd.read_file(output_path)
    assert len(saved) == len(clipped)


def test_write_water_for_area_without_intersection(map_order, tmp_path):
    """Water outside the study area yields no output file."""
    clipped = write_water_for_area(
        name="Kiruna",
        source_path=map_order,
        center_lon=20.25,
        center_lat=67.86,
        radius_km=1.0,
        output_dir=tmp_path,
        output_format="GeoJSON",
    )
    assert clipped.empty
    assert not (tmp_path / "water_surfaces.geojson").exists()


def test_mask_water_in_elevation(map_order, elevation_tile, tmp_path):
    """Water pixels become nodata; the rest of the raster is untouched."""
    water = load_water_surfaces(map_order)
    masked_path = mask_water_in_elevation(elevation_tile, water, nodata=-99.0)

    assert masked_path == tmp_path / "dem_water_masked.tif"
    with rasterio.open(masked_path) as masked:
        masked_data = masked.read(1)
        assert masked.nodata == -99.0

    with rasterio.open(elevation_tile) as source:
        original = source.read(1)

    # The lake spans the full tile, so every pixel is masked.
    assert np.all(masked_data == -99.0)
    assert np.any(original > 0)


def test_mask_water_in_elevation_partial(elevation_tile, tmp_path):
    """Only pixels covered by water are masked, others keep their values."""
    partial_lake = Polygon([(16.95, 59.5), (17.1, 59.5), (17.1, 59.7), (16.95, 59.7)])
    water = gpd.GeoDataFrame(
        {"objekttyp": ["Sjö"]}, geometry=[partial_lake], crs="EPSG:4326"
    )
    masked_path = mask_water_in_elevation(elevation_tile, water)

    with rasterio.open(masked_path) as masked:
        masked_data = masked.read(1)
        assert masked.nodata == FALLBACK_NODATA
    with rasterio.open(elevation_tile) as source:
        original = source.read(1)

    assert np.any(masked_data == FALLBACK_NODATA)
    keep = masked_data != FALLBACK_NODATA
    assert np.any(keep)
    assert np.array_equal(masked_data[keep], original[keep])


def test_mask_water_in_elevation_without_crs(elevation_tile):
    """Water surfaces without a CRS are rejected."""
    water = gpd.GeoDataFrame(
        {"objekttyp": ["Sjö"]}, geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]
    )
    with pytest.raises(ValueError, match="no CRS"):
        mask_water_in_elevation(elevation_tile, water)


def test_mask_water_in_tiles(tmp_path, map_order):
    """All tiles in a directory are masked into a sibling directory."""
    tile_dir = tmp_path / "elevation"
    tile_dir.mkdir()
    data = np.ones((2, 2), dtype=np.float32)
    for name in ("tile_1.tif", "tile_2.tif"):
        with rasterio.open(
            tile_dir / name,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(16.9, 59.7, 0.2, 0.2),
        ) as destination:
            destination.write(data, 1)

    water = load_water_surfaces(map_order)
    masked = mask_water_in_tiles(tile_dir, water)

    output_dir = tmp_path / "elevation_water_masked"
    assert [path.name for path in masked] == ["tile_1.tif", "tile_2.tif"]
    assert all(path.parent == output_dir for path in masked)
    for path in masked:
        with rasterio.open(path) as masked_tile:
            masked_data = masked_tile.read(1)
            assert np.any(masked_data == FALLBACK_NODATA)
            assert np.any(masked_data == 1.0)


def test_mask_water_in_tile_list_requires_output_dir(elevation_tile, map_order):
    """A tile list without an output directory is rejected."""
    water = load_water_surfaces(map_order)
    with pytest.raises(ValueError, match="output_dir"):
        mask_water_in_tiles([elevation_tile], water)
