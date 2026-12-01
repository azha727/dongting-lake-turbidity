# dongting-lake-turbidity
Four Python modules extracted and reorganised from the original RF workflow. This repository contains code only: no observations, coordinates, ROI boundaries, feature tables, credentials or trained models. It is a reference framework, not a release of the complete research dataset or a one-command reproduction of published tables.

## Modules

| File | Function |
| --- | --- |
| `spectral_indices.py` | Nine Sentinel-2 bands and six spectral indices. |
| `s2_features.py` | Monthly Sentinel-2 composites, point sampling and buffered DEM summaries. |
| `aef_features.py` | Annual 64-dimensional embeddings and optional keyed table integration. |
| `rf_model.py` | RF fitting, random split, spatial CV, independent-year evaluation and prediction. |

## Environment

Python 3.11 or later. Install `pip install -r requirements.txt`. Earth Engine extraction requires an enabled project and local authentication using `earthengine authenticate`. The RF module also runs on local feature tables without Earth Engine authentication. Do not commit authentication files. Dependencies other than scikit-learn are compatibility ranges, not a fully locked environment.

## Feature extraction

Provide your own Earth Engine point FeatureCollection. Each point must have a unique `sample_id`. For observation matching, subset the points by their observation year and month before calling `export_month`; the CLI samples every point in the supplied asset for the specified month. The framework does not invent monitoring locations or match individual observation dates automatically.

```bash
python s2_features.py --project YOUR_PROJECT --points-asset YOUR_POINTS_ASSET --year 2020 --month 1
```

Exports are asynchronous CSV tasks written to your Google Drive, not to this repository. Monitor completion in Earth Engine. Download and combine exports yourself, then join observations by sample ID and year/month. Keep keys unique on the observation side as appropriate for the intended sampling design.

The historical settings are preserved: `COPERNICUS/S2_SR_HARMONIZED`, scene cloud percentage <80, QA60 bits 10 and 11, reflectance scaling by 10000, indices calculated per scene and then median-composited. Only an empty scene collection triggers a 14-day extension on either side and a <90 cloud threshold; a collection with no valid pixels does not trigger fallback. `n_s2_images` counts scenes before pixel masking. `window_used` records the selected window.

Water is defined by JRC Global Surface Water v1.4 occurrence >=50. Spectral and embedding bands must all be valid at the sampled pixel; masked points are omitted. Sampling uses 10 m, which does not change the native resolution of coarser Sentinel-2 bands. AEF is sampled at the same point, not averaged over a lake or buffer. The latest available annual embedding at or before the requested year is selected within the ROI; `alphaearth_year_used` records that year. Missing annual embeddings raise an error rather than introducing zero vectors. Annual mosaics may still have local gaps.

DEM predictors are elevation, slope, aspect, local elevation-minus-neighbourhood mean and local elevation range. Neighbourhoods use a square one-pixel radius. Values are averaged within 60 m point buffers at a 30 m sampling scale; these buffers are not water-masked. Terrain follows the historical mosaic implementation; projection and local coverage should be checked when adapting it to another region.

### Historical QA60 behaviour

This release preserves the original QA60-only mask. Missing QA60 is not filled as clear sky; masked QA60 can eliminate otherwise available optical pixels. It does not implement a separate cloud-shadow mask. Cross-year QA60 availability must be checked before new extraction, especially for the affected 2022–2024 archive interval. This framework does not claim to resolve that historical issue or guarantee valid monthly coverage. Any replacement cloud mask should be versioned and evaluated separately.

## Spectral definitions

Reflectance is denoted by its band name; epsilon = 1e-6.

- FAI = B8 - [B6 + (B11 - B6) * (832.8 - 740.5) / (1613.7 - 740.5)].
- NDSSI = (B2 - B8) / (B2 + B8 + epsilon).
- NIR/red = B8 / (B4 + epsilon).
- NDWI uses Earth Engine `normalizedDifference([B3, B8])`, including its native masking of negative inputs.
- Red-edge ratio = B5 / (B4 + epsilon).
- Gitelson three-band feature = [1/(B4 + epsilon) - 1/(B5 + epsilon)] * B6.

These reproduce the implemented predictors, including the study's specific FAI baseline bands. They are feature definitions, not a physical turbidity inversion. No empirical NTU conversion or clipping to an arbitrary upper limit is performed.

## Model table

Supply a CSV with `target_raw`, `year`, `month`, `spatial_group` and all spectral, AEF (`A00`–`A63`) and DEM columns named in the modules. Month sine/cosine features are recalculated. The complete model has 86 predictors. The code retains 2017–2023, positive targets and complete predictor records. It does not delete the later experimental target strips, rescale targets or apply sample weights. Verify the measurement units in your own source table; predictions retain that target scale.

`spatial_group` must be supplied by the user and must represent the intended independent spatial blocks. Groups are not inferred from row IDs. Coordinates and the original spatial group assignments are deliberately not distributed. Deduplication and station-level matching must be resolved before building the table.

```bash
python rf_model.py train --input data/training_features.csv --output results/rf
python rf_model.py predict --input data/roi_features.csv --model results/rf/rf.joblib --output results/predictions.csv
```

The RF uses 100 trees, minimum split size 4, minimum leaf size 2, feature fraction 0.5 and seed 42. It fits log1p(target) and back-transforms predictions with expm1. Validation comprises a random 80/20 split, spatial GroupKFold(5), and a 2023 holdout trained on earlier retained years when both partitions are available. Spatial OOF metrics pool all held-out predictions; fold metrics are also exported. R2, RMSE and MAE use the original target scale; log1p R2 is reported separately. The final model is refitted to all retained records after evaluation.

Outputs are local prediction tables, metrics and a joblib model. Prediction excludes rows with incomplete features. Lake-level temporal aggregation, RTI construction, GeoDetector, plotting and later exclusion experiments are outside this release. Do not load joblib files from untrusted sources.

## Public collection identifiers

- Sentinel-2: `COPERNICUS/S2_SR_HARMONIZED`
- Water occurrence: `JRC/GSW1_4/GlobalSurfaceWater`
- AlphaEarth: `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`
- DEM: `COPERNICUS/DEM/GLO30`

Access to these services and their terms is separate from the code. No dataset is bundled. Live Earth Engine execution requires user-supplied assets and was not exercised as part of this packaging step.

