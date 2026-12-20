"""Raster loading, quality masking and aggregation into model cells."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from castor_model.evaluation.splits import assign_spatial_block_ids


@dataclass(frozen=True)
class LocalSceneAudit:
    """Offline QA and spatial-block summary of a local Landsat + DEM raster directory."""

    city_id: str
    scene_prefix: str
    height_px: int
    width_px: int
    total_pixels_30m: int
    cloud_masked_pixels: int
    water_pixels: int
    out_of_range_lst_pixels: int
    valid_land_pixels_30m: int
    valid_model_cells: int
    spatial_blocks_1km: int
    mean_lst_c: float
    std_lst_c: float
    min_lst_c: float
    max_lst_c: float
    mean_ndvi: float
    mean_elev_m: float
    ndvi_lst_pearson_r: float


def compute_slope_and_aspect(
    dem: np.ndarray, pixel_size_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive terrain slope (deg) and circular aspect components (sin, cos) from elevation."""
    grad_y, grad_x = np.gradient(dem.astype(np.float64), pixel_size_m)
    slope_rad = np.arctan(np.hypot(grad_x, grad_y))
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    aspect_rad = np.arctan2(-grad_x, grad_y)
    return (
        slope_deg,
        np.sin(aspect_rad).astype(np.float32),
        np.cos(aspect_rad).astype(np.float32),
    )


def tile_block_ids(shape, rows, columns):
    """Map 90 m pixels to 1 km blocks, with -1 outside the tile grid."""
    if (
        not np.issubdtype(rows.dtype, np.integer)
        or not np.issubdtype(columns.dtype, np.integer)
        or rows.size == 0
        or rows.shape != columns.shape
        or rows.ndim != 1
        or min(rows.min(), columns.min()) < 0
        or rows.max() >= shape[0]
        or columns.max() >= shape[1]
    ):
        raise ValueError("Expected paired integer cell indices inside the raster")
    y, x = np.ogrid[: shape[0], : shape[1]]
    block_row = (int(rows.max()) - y) * 90 // 1000
    block_col = (x - int(columns.min())) * 90 // 1000
    stride = int(block_col[0, columns.max()]) + 1
    # A column outside the stride would wrap into an adjacent block row.
    inside = (block_row >= 0) & (block_col >= 0) & (block_col < stride)
    return np.where(inside, block_row * stride + block_col, -1)


def block_mean_2d(array: np.ndarray, factor: int) -> np.ndarray:
    h, w = array.shape
    h_trim = (h // factor) * factor
    w_trim = (w // factor) * factor
    trimmed = array[:h_trim, :w_trim].reshape(
        h_trim // factor, factor, w_trim // factor, factor
    )
    valid = np.isfinite(trimmed)
    counts = np.sum(valid, axis=(1, 3))
    sums = np.sum(np.where(valid, trimmed, 0.0), axis=(1, 3))
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def _block_valid_fraction(mask: np.ndarray, factor: int) -> np.ndarray:
    h, w = mask.shape
    h_trim = (h // factor) * factor
    w_trim = (w // factor) * factor
    trimmed = mask[:h_trim, :w_trim].reshape(
        h_trim // factor, factor, w_trim // factor, factor
    )
    return np.mean(trimmed.astype(np.float32), axis=(1, 3))


def feature_support(optical_mask, thermal_mask, independent):
    return optical_mask if independent else optical_mask & thermal_mask


def audit_local_landsat_scene(
    scene_dir: Path,
    scene_prefix: str,
    dem_filename: str,
    city_id: str,
    spec_data: dict[str, Any],
    include_indices: bool = False,
    independent_predictors: bool = False,
) -> tuple[LocalSceneAudit, dict[str, np.ndarray]]:
    """Inspect a local Landsat C2 L2 + Copernicus DEM crop offline and aggregate to the configured grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    def _read(band_key: str) -> tuple[np.ndarray, Any, Any]:
        band_path = scene_dir / f"{scene_prefix}_{band_key}.tif"
        if not band_path.is_file():
            raise FileNotFoundError(f"Expected local Landsat band missing: {band_path}")
        with rasterio.open(band_path) as src:
            return src.read(1).astype(np.float32), src.transform, src.crs

    red_raw, transform, crs = _read("red")
    green_raw, _, _ = _read("green")
    blue_raw, _, _ = _read("blue")
    nir_raw, _, _ = _read("nir08")
    lwir_raw, _, _ = _read("lwir11")
    qa_raw, _, _ = _read("qa_pixel")

    scale_sr = 0.0000275
    offset_sr = -0.2
    red = np.where(red_raw > 0, red_raw * scale_sr + offset_sr, np.nan)
    green = np.where(green_raw > 0, green_raw * scale_sr + offset_sr, np.nan)
    blue = np.where(blue_raw > 0, blue_raw * scale_sr + offset_sr, np.nan)
    nir = np.where(nir_raw > 0, nir_raw * scale_sr + offset_sr, np.nan)

    t_cfg = spec_data["target"]
    lst_raw_c = np.where(
        lwir_raw > 0,
        lwir_raw * float(t_cfg["scale"]) + float(t_cfg["offset_k"]) - 273.15,
        np.nan,
    )

    qa_u16 = qa_raw.astype(np.uint16)
    cloud_mask = np.zeros(qa_u16.shape, dtype=bool)
    for bit in spec_data["qa"]["cloud_bit_positions"]:
        cloud_mask |= ((qa_u16 >> int(bit)) & 1).astype(bool)
    water_mask = ((qa_u16 >> int(spec_data["qa"]["water_bit_position"])) & 1).astype(
        bool
    )

    min_c = float(t_cfg["plausible_min_c"])
    max_c = float(t_cfg["plausible_max_c"])
    out_of_range = np.isfinite(lst_raw_c) & ((lst_raw_c < min_c) | (lst_raw_c > max_c))

    denom = nir + red
    ndvi = np.where(np.abs(denom) > 1e-6, (nir - red) / denom, np.nan)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    albedo_vis = (blue + green + red + nir) / 4.0

    dem_path = scene_dir / dem_filename
    if not dem_path.is_file():
        raise FileNotFoundError(f"Expected local DEM raster missing: {dem_path}")
    dem = np.empty(red.shape, dtype=np.float32)
    with rasterio.open(dem_path) as dsrc:
        reproject(
            source=rasterio.band(dsrc, 1),
            destination=dem,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.bilinear,
        )

    pixel_size_m = float(abs(transform.a))
    slope_deg, aspect_sin, aspect_cos = compute_slope_and_aspect(dem, pixel_size_m)

    optical = (~cloud_mask) & (~water_mask) & np.isfinite(ndvi) & np.isfinite(dem)
    thermal = (~out_of_range) & np.isfinite(lst_raw_c)
    valid_land = optical & thermal
    predictors = feature_support(optical, thermal, independent_predictors)
    lst_clean = np.where(valid_land, lst_raw_c, np.nan)
    ndvi_clean = np.where(predictors, ndvi, np.nan)
    albedo_clean = np.where(predictors, albedo_vis, np.nan)
    dem_clean = np.where(predictors, dem, np.nan)
    slope_clean = np.where(predictors, slope_deg, np.nan)
    asin_clean = np.where(predictors, aspect_sin, np.nan)
    acos_clean = np.where(predictors, aspect_cos, np.nan)

    # Aggregate 3x3 30 m pixels to 90 m grid aligned closely to Landsat 100 m native TIRS scale.
    factor = max(1, round(float(spec_data["grid"]["tabular_cell_m"]) / pixel_size_m))
    valid_frac = _block_valid_fraction(valid_land, factor)
    keep_cell = valid_frac >= float(spec_data["qa"]["min_valid_fraction_per_cell"])

    cell_lst = block_mean_2d(lst_clean, factor)
    cell_ndvi = block_mean_2d(ndvi_clean, factor)
    cell_albedo = block_mean_2d(albedo_clean, factor)
    cell_dem = block_mean_2d(dem_clean, factor)
    cell_slope = block_mean_2d(slope_clean, factor)
    cell_asin = block_mean_2d(asin_clean, factor)
    cell_acos = block_mean_2d(acos_clean, factor)

    keep_cell &= (
        np.isfinite(cell_lst)
        & np.isfinite(cell_ndvi)
        & np.isfinite(cell_dem)
        & np.isfinite(cell_albedo)
    )
    rows_c, cols_c = np.nonzero(keep_cell)

    step_m = pixel_size_m * factor
    x_m = float(transform.c) + (cols_c + 0.5) * step_m
    y_m = float(transform.f) - (rows_c + 0.5) * step_m
    block_ids = assign_spatial_block_ids(
        x_m, y_m, block_size_m=float(spec_data["grid"]["spatial_block_m"])
    )

    y_vals = cell_lst[rows_c, cols_c]
    ndvi_vals = cell_ndvi[rows_c, cols_c]
    elev_vals = cell_dem[rows_c, cols_c]
    pearson_r = float(np.corrcoef(ndvi_vals, y_vals)[0, 1]) if y_vals.size > 2 else 0.0

    audit = LocalSceneAudit(
        city_id=city_id,
        scene_prefix=scene_prefix,
        height_px=int(red.shape[0]),
        width_px=int(red.shape[1]),
        total_pixels_30m=int(red.size),
        cloud_masked_pixels=int(np.sum(cloud_mask)),
        water_pixels=int(np.sum(water_mask)),
        out_of_range_lst_pixels=int(np.sum(out_of_range)),
        valid_land_pixels_30m=int(np.sum(valid_land)),
        valid_model_cells=int(y_vals.size),
        spatial_blocks_1km=int(np.unique(block_ids).size),
        mean_lst_c=float(np.mean(y_vals)),
        std_lst_c=float(np.std(y_vals)),
        min_lst_c=float(np.min(y_vals)),
        max_lst_c=float(np.max(y_vals)),
        mean_ndvi=float(np.mean(ndvi_vals)),
        mean_elev_m=float(np.mean(elev_vals)),
        ndvi_lst_pearson_r=pearson_r,
    )

    arrays = {
        "lst_c": y_vals.astype(np.float32),
        "ndvi": ndvi_vals.astype(np.float32),
        "albedo_vis": cell_albedo[rows_c, cols_c].astype(np.float32),
        "elev_m": elev_vals.astype(np.float32),
        "slope_deg": cell_slope[rows_c, cols_c].astype(np.float32),
        "aspect_sin": cell_asin[rows_c, cols_c].astype(np.float32),
        "aspect_cos": cell_acos[rows_c, cols_c].astype(np.float32),
        "block_id": block_ids,
    }
    if include_indices:
        arrays.update(row_index=rows_c, column_index=cols_c)
    return audit, arrays
