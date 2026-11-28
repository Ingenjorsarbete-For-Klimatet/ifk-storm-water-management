"""Configuration models and shared defaults for the analysis workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

# Uniform infiltration fraction assumed by every rainfall analysis that gives
# no infiltration fraction or capacity of its own.
DEFAULT_INFILTRATION_FRACTION = 0.5


class DownloadConfig(BaseModel):
    """Inputs for downloading elevation tiles for a study area."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    center_lon: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)
    center_lat: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    radius_km: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    bbox: tuple[float, float, float, float] | None = None
    output_dir: Path | None = None
    collection: str = "dtm-cog"

    @field_validator("name", "collection")
    @classmethod
    def _require_non_blank(cls, value: str, info: ValidationInfo) -> str:
        """Reject blank names and STAC collection identifiers."""
        if not value.strip():
            label = (
                "Download location name"
                if info.field_name == "name"
                else "STAC collection"
            )
            raise ValueError(f"{label} cannot be empty.")
        return value

    @model_validator(mode="after")
    def _validate_location(self) -> Self:
        """Require either a bbox or both center coordinates, with ordered bounds."""
        if self.bbox is None:
            if self.center_lon is None or self.center_lat is None:
                raise ValueError(
                    "Supply either bbox or both center longitude and latitude."
                )
        else:
            min_lon, min_lat, max_lon, max_lat = self.bbox
            if not -180 <= min_lon < max_lon <= 180:
                raise ValueError(
                    "Longitude bounds must satisfy -180 <= min < max <= 180."
                )
            if not -90 <= min_lat < max_lat <= 90:
                raise ValueError("Latitude bounds must satisfy -90 <= min < max <= 90.")
        return self


class AnalysisConfig(BaseModel):
    """Inputs and options for one location-independent terrain analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_dir: Path
    output_dir: Path
    center_lon: float = Field(ge=-180, le=180, allow_inf_nan=False)
    center_lat: float = Field(ge=-90, le=90, allow_inf_nan=False)
    output_prefix: str = "analysis"
    rainfall_mm: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    prepare_basins_only: bool = False
    infiltration_fraction: float | None = Field(default=None, ge=0, le=1)
    infiltration_capacity_mm_h: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    rainfall_duration_hours: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    minimum_depression_depth_m: float = Field(default=0.02, ge=0, allow_inf_nan=False)
    minimum_basin_area_m2: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    west_km: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    east_km: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    north_km: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    south_km: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    buffer_west_km: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    buffer_east_km: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    buffer_north_km: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    buffer_south_km: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    dry_run: bool = False

    @field_validator("output_prefix")
    @classmethod
    def _require_filename_component(cls, value: str) -> str:
        """Reject empty prefixes and anything that is not a single file name."""
        if not value or Path(value).name != value:
            raise ValueError("Output prefix must be a non-empty filename component.")
        return value

    @model_validator(mode="after")
    def _validate_rainfall_options(self) -> Self:
        """Cross-check rainfall, infiltration, and storm-duration options."""
        if self.prepare_basins_only and self.rainfall_mm is not None:
            raise ValueError("Basins-only preparation cannot include rainfall.")
        if self.rainfall_mm is None and any(
            value is not None
            for value in (
                self.infiltration_fraction,
                self.infiltration_capacity_mm_h,
                self.rainfall_duration_hours,
            )
        ):
            raise ValueError("Infiltration and duration options require rainfall.")
        if self.infiltration_capacity_mm_h is not None:
            if self.rainfall_duration_hours is None:
                raise ValueError(
                    "Infiltration capacity requires a positive storm duration."
                )
        elif self.rainfall_duration_hours is not None:
            raise ValueError("Storm duration requires an infiltration capacity.")
        return self


class PySwmmConfig(BaseModel):
    """Inputs and options for one location-independent conceptual SWMM run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_rainfall_mm: float = Field(default=100.0, ge=0, allow_inf_nan=False)
    duration_hours: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    drain_hours: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    report_interval_minutes: int = 5
    minimum_storage_basin_area_m2: float = Field(
        default=50.0, ge=0, allow_inf_nan=False
    )
    spill_channel_width_m: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    spill_channel_roughness: float = Field(default=0.03, gt=0, allow_inf_nan=False)
    overwrite: bool = False

    @field_validator("report_interval_minutes")
    @classmethod
    def _require_divisor_of_hour(cls, value: int) -> int:
        """Require a positive whole number of minutes that divides 60 evenly."""
        if value <= 0 or 60 % value:
            raise ValueError(
                "Report interval must be a positive whole number of minutes"
                " that divides 60 evenly."
            )
        return value
