# Remote Sensing and Machine Learning for Assessing Turbidity Dynamics in Floodplain Lakes

### A Case Study of the Dongting Lake Region, China (2020–2025)

**Author:** Alexander (Anpei) Zhai  
**Institution:** School of Environment, Waipapa Taumata Rau | University of Auckland  
**Programme:** Master of Science in Geography

## 1. Overview

This repository provides a Python-based framework accompanying an MSc thesis on the spatiotemporal dynamics of turbidity in 15 floodplain lakes in the Dongting Lake Region, China, from 2020 to 2025.

The framework integrates Sentinel-2 spectral features, AlphaEarth Foundations (AEF) embeddings, cyclical temporal variables and terrain information for lake turbidity estimation using random forest (RF) regression.

This release implements selected methodological components described in the thesis. It is a revised implementation rather than an archived version of the original analytical workflow. Exact reproduction of the reported numerical results has not been verified.

## 2. Repository Structure

| File | Description |
|---|---|
| `spectral_indices.py` | Spectral index calculation and feature construction |
| `s2_features.py` | Sentinel-2 preprocessing and spectral feature extraction |
| `aef_features.py` | Annual AEF embedding and terrain feature extraction |
| `rf_model.py` | RF model training, validation and turbidity prediction |
| `requirements.txt` | Python dependencies |

## 3. Installation

Python 3.11 or later is required. Install the dependencies using:

```bash
pip install -r requirements.txt
```

The scikit-learn version is pinned to 1.7.2. Google Earth Engine authentication and an enabled Google Cloud project are required for satellite feature extraction.

```bash
earthengine authenticate
```

## 4. Satellite Feature Extraction

Feature extraction requires a user-supplied point FeatureCollection containing unique `sample_id` values. Training observations must correspond to the specified year and month. Measurement metadata should be retained separately and joined using sample identifiers, year and month.

Example commands:

```bash
python s2_features.py --mode training --project YOUR_PROJECT --points-asset YOUR_ASSET --year 2020 --month 1

python s2_features.py --mode roi --project YOUR_PROJECT --points-asset YOUR_ASSET --year 2020 --month 1
```

### 4.1 Sentinel-2 Preprocessing

| Parameter | Configuration |
|---|---|
| Satellite product | Sentinel-2 Level-2A SR Harmonized |
| Training scene cloud cover | <20% |
| ROI scene cloud cover | <50% |
| Fallback cloud cover | <80% |
| Fallback temporal extension | ±14 days |
| Temporal compositing | Monthly median |
| Reflectance scaling | 0.0001 |
| Historical water occurrence | ≥50% |
| Training buffer radius | 60 m |
| Spectral extraction scale | 10 m |
| Minimum valid-water fraction | 30% |

Spectral indices are calculated before monthly median compositing. QA60 bits 10 and 11 are used to mask opaque and cirrus clouds where valid QA60 observations are available. Where QA60 is unavailable, cloud screening relies on scene-level filtering and temporal compositing. No additional cloud-shadow mask is applied.

Training spectral features are averaged over valid water pixels within 60 m buffers. The valid-water fraction is calculated relative to all pixels within each buffer, including land and masked observations. ROI features are extracted at fixed sampling locations.

The fallback rule is activated only when the initial image collection is empty.

### 4.2 AlphaEarth Foundations and Terrain Features

Annual AEF embeddings comprise 64 dimensions (A00–A63). Training features are averaged within 60 m buffers without applying the water mask, allowing surrounding terrestrial features to contribute to the environmental representation. ROI extraction is point-based.

The most recent available embedding year not later than the requested year is used when corresponding annual data are unavailable. The actual embedding year is retained in the exported metadata.

Terrain features are derived from Copernicus DEM GLO-30 using 60 m buffers at a 30 m analysis scale.

Exports include the embedding year, acquisition window and number of selected Sentinel-2 scenes. Earth Engine exports are submitted as asynchronous Google Drive tasks.

## 5. Predictor Variables

The RF implementation incorporates 86 predictor variables.

| Predictor group | Variables | Number |
|---|---|---:|
| Spectral bands | B2–B8, B8A, B11 | 9 |
| Derived spectral features | FAI, NDSSI, NIR/Red, NDWI, 3BDA, B6/B4 | 6 |
| Temporal features | Month sine and cosine | 2 |
| AEF embeddings | A00–A63 | 64 |
| Terrain features | Elevation, slope, aspect, TPI, roughness | 5 |
| **Total** | | **86** |

The spectral feature implementations are provided in `spectral_indices.py`. The modified FAI uses Sentinel-2 bands B6, B8 and B11. An epsilon of 10⁻⁶ is applied to selected ratio denominators. NDWI is calculated using the Earth Engine `normalizedDifference` function.

TPI and roughness are calculated from local elevation neighbourhoods using a square one-pixel-radius kernel.

## 6. Random Forest Modelling

The modelling module requires a locally prepared CSV file containing the predictor variables, measured turbidity (`target_raw`), year, month and spatial group identifiers.

Only positive turbidity observations and complete feature records from 2018 to 2023 are retained. Spatial grouping, duplicate-record handling and observation matching must be completed before model training.

### 6.1 Model Configuration

| Parameter | Value |
|---|---:|
| Number of trees | 500 |
| Minimum samples per split | 4 |
| Minimum samples per leaf | 2 |
| Maximum features | 1.0 |
| Maximum tree depth | Unrestricted |
| Random seed | 42 |
| Bootstrap sampling | Enabled |

The response variable is log1p-transformed before model fitting. Predictions are subsequently back-transformed using Duan's smearing estimator to account for retransformation bias.

In this implementation, the smearing factor is estimated from out-of-bag residuals within each training partition. Validation observations are excluded from its calculation. The final fitted model retains its corresponding smearing factor for subsequent prediction.

### 6.2 Model Validation

Three validation schemes are implemented:

- Random 80:20 training–testing partition.
- Spatial five-fold cross-validation using GroupKFold.
- Independent year validation, using 2018–2022 for training and 2023 for testing, where available.

Model performance is evaluated using R², RMSE and MAE. Log-scale R² is also provided as a supplementary diagnostic. Spatial cross-validation metrics are reported as arithmetic means across the five folds.

Following validation, the model is refitted using all retained observations.

### 6.3 Training and Prediction

```bash
python rf_model.py train --input data/training_features.csv --output results/rf

python rf_model.py predict --input data/roi_features.csv --model results/rf/rf.joblib --output results/predictions.csv
```

Only trusted model files should be loaded using joblib.

## 7. Data Sources

| Dataset | Provider / Collection |
|---|---|
| Sentinel-2 SR Harmonized | `COPERNICUS/S2_SR_HARMONIZED` |
| JRC Global Surface Water | `JRC/GSW1_4/GlobalSurfaceWater` |
| AlphaEarth Foundations | `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` |
| Copernicus DEM GLO-30 | `COPERNICUS/DEM/GLO30` |

Access to these datasets is governed by the terms and conditions of their respective providers.

## 8. Data and Code Availability

This repository contains selected components of the research workflow rather than the complete analytical pipeline. Original in-situ observations, monitoring station coordinates, Earth Engine assets, processed datasets, research results and fitted models are not distributed.

Lake-level aggregation, relative turbidity index (RTI) calculation, hotspot analysis, temporal coupling analysis, GeoDetector analysis and figure generation are outside the scope of this release.

Python syntax checks and synthetic-data model tests have been conducted. Live Earth Engine extraction and reproduction of the thesis results using the original datasets have not been independently verified. Further methodological details are documented in the accompanying thesis.

## 9. References and Technical Resources

- [Sentinel-2 Surface Reflectance Harmonized — Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [RandomForestRegressor — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association, 78*(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017

