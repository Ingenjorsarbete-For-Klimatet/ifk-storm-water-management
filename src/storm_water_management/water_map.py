"""Mask water surfaces in elevation tiles with Lantmäteriet map data.

The water surfaces come from a Lantmäteriet Topografi map, which cannot
be fetched through the STAC API used for elevation tiles: it is ordered
through Geotorget and downloaded with the ifk-lantmateriet package's
``Lantmateriet`` class, which requires a LANTMATERIET_API_TOKEN
environment variable. The order's GPKG layers are then read directly,
their water surfaces are clipped to the study area used for the elevation
tiles, and the water is burned into the elevation rasters as nodata.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio import features
from shapely.geometry import box

from storm_water_management.elevation_download import (
    bbox_for_radius,
    location_slug,
    validate_bbox,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WATER_ROOT = PROJECT_ROOT / "data" / "water"

# Object types that carry water surfaces in the Topografi map layers,
# following ifk-lantmateriet's ground-water configuration.
WATER_OBJECT_TYPES = frozenset(
    {"Anlagt vatten", "Hav", "Sjö", "Vattendragsyta", "Vattenyta"}
)

# Fallback nodata value used when an elevation tile carries none of its own.
FALLBACK_NODATA = -9999.0


def download_map_order(order_id: str, save_path: Path) -> None:
    """Download a Geotorget map order into save_path.

    The order is placed in Lantmäteriet's customer portal. The download
    requires the LANTMATERIET_API_TOKEN environment variable; the import
    of lantmateriet.api is deferred to this function for that reason.

    Args:
        order_id: Lantmäteriet order id to download
        save_path: directory to save the downloaded files to
    """
    from lantmateriet.api import Lantmateriet

    client = Lantmateriet(order_id, str(save_path))
    for file in client.available_files:
        client.download(file)


def load_water_surfaces(
    source_path: Path,
    water_types: frozenset[str] = WATER_OBJECT_TYPES,
) -> gpd.GeoDataFrame:
    """Read map layers and return their water surfaces in EPSG:4326.

    Args:
        source_path: directory holding a downloaded Topografi order or the
            files extracted from it; GPKG layers are read directly, and
            vector files produced by ifk-lantmateriet's extract command
            are also accepted. Only layers with an objekttyp column are
            considered.
        water_types: objekttyp values that carry water surfaces

    Returns:
        water surfaces, empty when the map holds none
    """
    source_path = Path(source_path)
    files = sorted(
        {
            path
            for pattern in ("*.gpkg", "*.fgb", "*.geojson")
            for path in source_path.rglob(pattern)
        }
    )
    frames: list[gpd.GeoDataFrame] = []
    for file in files:
        if file.suffix.lower() == ".gpkg":
            layer_names = gpd.list_layers(file)["name"]
            source_layers = [(file, layer) for layer in layer_names]
        else:
            source_layers = [(file, None)]
        for source_file, layer_name in source_layers:
            if layer_name is None:
                layer = gpd.read_file(source_file)
            else:
                layer = gpd.read_file(source_file, layer=layer_name)
            if "objekttyp" not in layer.columns:
                continue
            water = layer[layer["objekttyp"].isin(water_types)]
            if water.empty:
                continue
            if water.crs is not None and water.crs.to_epsg() != 4326:
                water = water.to_crs(epsg=4326)
            frames.append(water)
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True))


def write_water_for_area(
    *,
    name: str,
    source_path: Path,
    center_lon: float | None = None,
    center_lat: float | None = None,
    radius_km: float = 10.0,
    bbox: tuple[float, float, float, float] | None = None,
    water_types: frozenset[str] = WATER_OBJECT_TYPES,
    output_dir: Path | None = None,
    output_format: str = "FlatGeobuf",
) -> gpd.GeoDataFrame:
    """Clip the map's water surfaces to the elevation study area.

    The study area is resolved exactly like the elevation tile download
    (same center point and radius, or the same bbox), so the water
    surfaces cover the same area as the DTM tiles.

    Args:
        name: display name of the location, used for the output directory
        source_path: directory holding the map order or extracted layers
        center_lon: center longitude in degrees, required if bbox is not given
        center_lat: center latitude in degrees, required if bbox is not given
        radius_km: search radius in kilometres around the center coordinate
        bbox: bounding box as (min_lon, min_lat, max_lon, max_lat)
        water_types: objekttyp values that carry water surfaces
        output_dir: directory to save the clipped water to, defaults to
            data/water/<name-slug>
        output_format: vector driver, either "GeoJSON" or "FlatGeobuf"

    Returns:
        the clipped water surfaces in EPSG:4326, empty when none intersect
    """
    slug = location_slug(name)
    if bbox is None:
        if center_lon is None or center_lat is None:
            raise ValueError(
                "Supply either bbox or both center longitude and latitude."
            )
        search_bbox = bbox_for_radius(radius_km, center_lon, center_lat)
    else:
        search_bbox = bbox
    validate_bbox(search_bbox)
    water = load_water_surfaces(source_path, water_types)
    if water.empty:
        print("No water surfaces found in the map layers.")
        return water

    clipped = gpd.clip(water, box(*search_bbox))
    if clipped.empty:
        print(f"No water surfaces intersect the study area for {name}.")
        return clipped

    destination_dir = output_dir or DEFAULT_WATER_ROOT / slug
    destination_dir.mkdir(parents=True, exist_ok=True)
    file_extension = "fgb" if output_format == "FlatGeobuf" else "geojson"
    output_path = destination_dir / f"water_surfaces.{file_extension}"
    clipped.to_file(output_path, driver=output_format)
    print(f"Water surfaces for {name} saved to {output_path}.")
    return clipped


def mask_water_in_elevation(
    elevation_path: Path,
    water: gpd.GeoDataFrame,
    output_path: Path | None = None,
    nodata: float | None = None,
    all_touched: bool = False,
) -> Path:
    """Burn water surfaces into an elevation raster as nodata.

    Args:
        elevation_path: elevation raster (GeoTIFF) to mask
        water: water surfaces; any CRS, reprojected onto the raster grid
        output_path: path for the masked raster, defaults to
            <elevation-stem>_water_masked.tif beside the source
        nodata: value to write where water covers the raster, defaults to
            the raster's own nodata, or -9999.0 when it carries none
        all_touched: burn every pixel a water polygon touches, not only
            those whose center lies inside

    Returns:
        path to the masked raster

    Raises:
        ValueError
    """
    elevation_path = Path(elevation_path)
    if output_path is None:
        output_path = elevation_path.with_name(
            f"{elevation_path.stem}_water_masked.tif"
        )
    output_path = Path(output_path)

    with rasterio.open(elevation_path) as source:
        profile = source.profile
        data = source.read(1)
        nodata_value = nodata if nodata is not None else source.nodata
        if nodata_value is None:
            nodata_value = FALLBACK_NODATA
        if water.crs is None:
            raise ValueError("The water surfaces carry no CRS.")
        water_on_grid = water.to_crs(source.crs)
        if not water_on_grid.empty:
            water_mask = features.geometry_mask(
                water_on_grid.geometry,
                out_shape=(source.height, source.width),
                transform=source.transform,
                invert=True,
                all_touched=all_touched,
            )
            data[water_mask] = nodata_value

    profile.update(nodata=nodata_value)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as destination:
        destination.write(data, 1)
    return output_path


def mask_water_in_tiles(
    tiles: Path | list[Path],
    water: gpd.GeoDataFrame,
    output_dir: Path | None = None,
    nodata: float | None = None,
    all_touched: bool = False,
) -> list[Path]:
    """Mask water in every elevation tile of a study area.

    Args:
        tiles: elevation tile directory (all *.tif inside are masked) or
            an explicit list of tile paths
        water: water surfaces; any CRS, reprojected per tile
        output_dir: directory for the masked tiles, keeping the original
            file names; defaults to a sibling directory of a tile
            directory, suffixed with "_water_masked"
        nodata: value to write where water covers a tile
        all_touched: burn every pixel a water polygon touches

    Returns:
        paths to the masked tiles
    """
    if isinstance(tiles, (str, Path)):
        tile_dir = Path(tiles)
        tile_paths = sorted(tile_dir.glob("*.tif"))
        if output_dir is None:
            output_dir = tile_dir.with_name(f"{tile_dir.name}_water_masked")
        else:
            output_dir = Path(output_dir)
    else:
        tile_paths = [Path(tile) for tile in tiles]
        if output_dir is None:
            raise ValueError("Pass output_dir when masking a list of tiles.")
        output_dir = Path(output_dir)

    masked: list[Path] = []
    for tile_path in tile_paths:
        output_path = output_dir / tile_path.name
        masked.append(
            mask_water_in_elevation(
                tile_path,
                water,
                output_path=output_path,
                nodata=nodata,
                all_touched=all_touched,
            )
        )
    print(f"Masked {len(masked)} tile(s) in {output_dir}.")
    return masked
