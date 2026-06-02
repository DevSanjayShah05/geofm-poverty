"""
scripts/ingest_gee.py

Pull Sentinel-2 + VIIRS tiles for specified countries from Google Earth Engine
and export as normalized GeoTIFF tiles to Google Cloud Storage.

Usage:
    python scripts/ingest_gee.py --country KEN --year 2022
    python scripts/ingest_gee.py --all-countries --year 2022

Prerequisites:
    1. Authenticate: `earthengine authenticate`
    2. Set env vars: GEE_PROJECT_ID, GCS_BUCKET
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import ee
import geemap
import yaml

# Load country list from config
CFG_PATH = Path(__file__).parent.parent / "configs" / "data.yaml"


def init_gee():
    """Authenticate and initialize Earth Engine."""
    project = os.environ.get("GEE_PROJECT_ID")
    if not project:
        raise EnvironmentError("Set GEE_PROJECT_ID environment variable")
    ee.Initialize(project=project)
    print(f"Earth Engine initialized (project: {project})")


def get_sentinel2_composite(
    country_iso: str,
    year: int,
    cloud_pct: int = 20,
) -> ee.Image:
    """
    Build a median Sentinel-2 L2A annual composite for a country,
    cloud-masked and clipped to country boundary.

    Returns a 10-band image (B2–B8A, B11, B12 + VIIRS avg_rad).
    """
    # Country boundary from FAO GAUL
    boundary = (
        ee.FeatureCollection("FAO/GAUL/2015/level0")
        .filter(ee.Filter.eq("ADM0_CODE", _iso_to_gaul(country_iso)))
        .geometry()
    )

    start = f"{year}-01-01"
    end   = f"{year}-12-31"

    # Sentinel-2 L2A with cloud masking
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(boundary)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .map(_mask_s2_clouds)
        .select(["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"])
        .median()
        .clip(boundary)
    )

    # VIIRS nighttime lights annual composite
    viirs = (
        ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
        .filterDate(start, end)
        .select("avg_rad")
        .median()
        .clip(boundary)
        .rename("VIIRS")
    )

    # Normalize S2 bands to [0, 1] (divide by 10000)
    s2_norm = s2.divide(10000).toFloat()
    # Log-scale VIIRS (handles large dynamic range)
    viirs_norm = viirs.log1p().divide(10).toFloat()

    return s2_norm.addBands(viirs_norm)


def _mask_s2_clouds(image: ee.Image) -> ee.Image:
    """Apply Sentinel-2 cloud mask using SCL band."""
    scl = image.select("SCL")
    # Keep: vegetation(4), bare soil(5), water(6), unclassified(7), snow/ice(11)
    cloud_mask = (
        scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))  # clouds + shadow
        .Not()
    )
    return image.updateMask(cloud_mask)


def export_tiles_to_gcs(
    image: ee.Image,
    country_iso: str,
    year: int,
    gcs_bucket: str,
    tile_size: int = 256,
    scale: int = 10,
) -> list[str]:
    """
    Export country composite as tiled GeoTIFFs to GCS.
    Returns list of submitted task IDs.
    """
    task_id = f"{country_iso}_{year}"
    folder = f"geofm_poverty/{country_iso}/{year}"

    task = ee.batch.Export.image.toCloudStorage(
        image=image,
        description=task_id,
        bucket=gcs_bucket,
        fileNamePrefix=f"{folder}/{country_iso}_{year}",
        scale=scale,
        crs="EPSG:4326",
        maxPixels=1e11,
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True},
    )
    task.start()
    print(f"  Submitted GEE export task: {task_id} (id: {task.id})")
    return [task.id]


def wait_for_tasks(task_ids: list[str], poll_interval: int = 60):
    """Poll GEE task status until all complete."""
    print(f"Waiting for {len(task_ids)} tasks...")
    while task_ids:
        time.sleep(poll_interval)
        still_running = []
        for tid in task_ids:
            status = ee.data.getTaskStatus(tid)[0]
            state = status["state"]
            if state in ("COMPLETED",):
                print(f"  ✓ Task {tid} completed")
            elif state in ("FAILED", "CANCELLED"):
                print(f"  ✗ Task {tid} {state}: {status.get('error_message', '')}")
            else:
                still_running.append(tid)
        task_ids = still_running
        if task_ids:
            print(f"  Still running: {len(task_ids)} tasks...")
    print("All tasks complete.")


def _iso_to_gaul(iso3: str) -> int:
    """Map ISO3 country code to FAO GAUL ADM0_CODE (partial list)."""
    # Full mapping omitted for brevity — use a complete lookup table in production
    mapping = {
        "KEN": 130, "ETH": 79, "GHA": 89, "NGA": 182, "TZA": 257,
        "UGA": 269, "ZMB": 288, "BGD": 19, "NPL": 175, "IND": 115,
    }
    if iso3 not in mapping:
        raise ValueError(f"Add GAUL code for {iso3} to the mapping in ingest_gee.py")
    return mapping[iso3]


def main():
    parser = argparse.ArgumentParser(description="Ingest Sentinel-2 data via GEE")
    parser.add_argument("--country", type=str, help="ISO3 country code (e.g. KEN)")
    parser.add_argument("--all-countries", action="store_true")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--wait", action="store_true", help="Block until tasks complete")
    args = parser.parse_args()

    with open(CFG_PATH) as f:
        cfg = yaml.safe_load(f)

    init_gee()
    gcs_bucket = os.environ.get("GCS_BUCKET")
    if not gcs_bucket:
        raise EnvironmentError("Set GCS_BUCKET environment variable")

    countries = (
        cfg["countries"]["pretrain"] if args.all_countries
        else [args.country]
    )

    all_task_ids = []
    for iso in countries:
        print(f"\nProcessing {iso} ({args.year})...")
        try:
            image = get_sentinel2_composite(iso, args.year)
            task_ids = export_tiles_to_gcs(image, iso, args.year, gcs_bucket)
            all_task_ids.extend(task_ids)
        except Exception as e:
            print(f"  ERROR for {iso}: {e}")

    if args.wait and all_task_ids:
        wait_for_tasks(all_task_ids)
    else:
        print(f"\nSubmitted {len(all_task_ids)} tasks. Monitor at: https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
