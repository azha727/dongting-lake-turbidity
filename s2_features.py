"""Monthly Earth Engine feature extraction from caller-supplied points."""

import argparse
import calendar
import math
from datetime import date, timedelta
from pathlib import Path

import ee

from aef_features import annual_embeddings
from spectral_indices import add_indices, SPECTRAL_FEATURES


def mask_qa60(image):
    qa = image.select("QA60")
    clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)).unmask(1)
    return image.updateMask(clear).select("B.*").divide(10000)


def monthly_spectral(year, month, bounds, mode="roi"):
    cloud_limit = 20 if mode == "training" else 50
    start = date(year, month, 1)
    end = start + timedelta(days=calendar.monthrange(year, month)[1])
    base = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(bounds)
    scenes = base.filterDate(str(start), str(end)).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_limit))
    count = int(scenes.size().getInfo())
    window = "core"
    if count == 0:
        scenes = base.filterDate(str(start - timedelta(days=14)), str(end + timedelta(days=14)))
        scenes = scenes.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80))
        count = int(scenes.size().getInfo())
        window = "fallback_14d"
    if count == 0:
        raise ValueError(f"No Sentinel-2 scenes for {year}-{month:02d}")
    water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)
    image = scenes.map(mask_qa60).map(add_indices).median().updateMask(water)
    return image, {"n_s2_images": count, "window_used": window}


def terrain_features():
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("dem_elevation")
    terrain = ee.Terrain.products(dem)
    kernel = ee.Kernel.square(1, "pixels", False)
    return ee.Image.cat([
        dem, terrain.select("slope").rename("dem_slope"),
        terrain.select("aspect").rename("dem_aspect"),
        dem.subtract(dem.reduceNeighborhood(ee.Reducer.mean(), kernel)).rename("dem_tpi"),
        dem.reduceNeighborhood(ee.Reducer.max(), kernel).subtract(
            dem.reduceNeighborhood(ee.Reducer.min(), kernel)).rename("dem_roughness"),
    ])


def export_month(points, year, month, description, folder, mode="roi"):
    bounds = points.geometry().bounds()
    spectral, metadata = monthly_spectral(year, month, bounds, mode)
    embeddings, used_year = annual_embeddings(year, bounds)
    image = spectral.addBands(embeddings)
    image = image.updateMask(image.mask().reduce(ee.Reducer.min()))
    buffered = points.map(lambda f: f.setGeometry(f.geometry().buffer(60)))
    terrain = terrain_features().reduceRegions(
        collection=buffered, reducer=ee.Reducer.mean(), scale=30, tileScale=4)
    joined = ee.Join.saveFirst("terrain").apply(
        points, terrain, ee.Filter.equals(leftField="sample_id", rightField="sample_id"))
    dem_names = ["dem_aspect", "dem_elevation", "dem_roughness", "dem_slope", "dem_tpi"]
    points_with_dem = ee.FeatureCollection(joined).map(
        lambda f: f.set(ee.Feature(f.get("terrain")).toDictionary(dem_names)).select(
            ee.List(f.propertyNames()).remove("terrain").cat(dem_names).distinct()))
    metadata.update(year=year, month=month, alphaearth_year_used=used_year,
                    month_sin=math.sin(2 * math.pi * month / 12),
                    month_cos=math.cos(2 * math.pi * month / 12))
    if mode == "training":
        buffered = points_with_dem.map(lambda f: f.setGeometry(f.geometry().buffer(60)))
        valid = spectral.select(SPECTRAL_FEATURES).mask().reduce(ee.Reducer.min())
        valid = valid.unmask(0, False).rename("valid_water_fraction")
        optical = spectral.addBands(valid).reduceRegions(
            collection=buffered, reducer=ee.Reducer.mean(), scale=10, tileScale=4)
        optical = optical.filter(ee.Filter.gte("valid_water_fraction", 0.30))
        aef = embeddings.reduceRegions(collection=buffered, reducer=ee.Reducer.mean(),
                                       scale=10, tileScale=4)
        matched = ee.Join.saveFirst("aef").apply(
            optical, aef, ee.Filter.equals(leftField="sample_id", rightField="sample_id"))
        from aef_features import AEF_FEATURES
        sampled = ee.FeatureCollection(matched).map(
            lambda f: f.set(ee.Feature(f.get("aef")).toDictionary(AEF_FEATURES))
            .select(ee.List(f.propertyNames()).remove("aef").cat(AEF_FEATURES).distinct())
            .setGeometry(None).set(metadata))
    else:
        sampled = image.sampleRegions(collection=points_with_dem, scale=10,
                                      geometries=False, tileScale=4).map(lambda f: f.set(metadata))
    task = ee.batch.Export.table.toDrive(collection=sampled, description=description,
                                         folder=folder, fileFormat="CSV")
    task.start()
    return task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["training", "roi"], default="roi")
    parser.add_argument("--project", required=True)
    parser.add_argument("--points-asset", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--month", type=int, choices=range(1, 13), required=True)
    parser.add_argument("--drive-folder", default="rf_features")
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    name = f"rf_features_{args.year}_{args.month:02d}"
    task = export_month(ee.FeatureCollection(args.points_asset), args.year, args.month,
                        name, args.drive_folder, args.mode)
    print(f"Export submitted: {task.id}")


if __name__ == "__main__":
    main()
