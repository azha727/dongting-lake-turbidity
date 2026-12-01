"""Train and evaluate the original spectral + month + AEF + DEM RF."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, train_test_split

from aef_features import AEF_FEATURES
from spectral_indices import SPECTRAL_FEATURES

DEM_FEATURES = ["dem_aspect", "dem_elevation", "dem_roughness", "dem_slope", "dem_tpi"]
FEATURES = SPECTRAL_FEATURES + ["month_sin", "month_cos"] + AEF_FEATURES + DEM_FEATURES


def new_model():
    return RandomForestRegressor(n_estimators=100, min_samples_split=4,
                                 min_samples_leaf=2, max_features=0.5,
                                 random_state=42, n_jobs=-1)


def prepare(frame, training=True):
    data = frame.replace([np.inf, -np.inf], np.nan).copy()
    month = pd.to_numeric(data["month"], errors="raise")
    if not month.between(1, 12).all():
        raise ValueError("month must be between 1 and 12")
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)
    required = FEATURES.copy()
    if training:
        data["target_raw"] = pd.to_numeric(data["target_raw"], errors="coerce")
        data = data.loc[data["year"].between(2017, 2023) & data["target_raw"].gt(0)]
        required += ["target_raw", "spatial_group"]
    return data.dropna(subset=required).reset_index(drop=True)


def metrics(observed, predicted):
    return {"n": len(observed), "R2": float(r2_score(observed, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(observed, predicted))),
            "MAE": float(mean_absolute_error(observed, predicted)),
            "R2_log1p": float(r2_score(np.log1p(observed), np.log1p(predicted)))}


def evaluate(data, train, test):
    model = new_model().fit(data.iloc[train][FEATURES], np.log1p(data.iloc[train].target_raw))
    prediction = np.expm1(model.predict(data.iloc[test][FEATURES]))
    return prediction, metrics(data.iloc[test].target_raw, prediction)


def train_model(input_path, output):
    output.mkdir(parents=True, exist_ok=True)
    data = prepare(pd.read_csv(input_path))
    if data.spatial_group.nunique() < 5:
        raise ValueError("Spatial five-fold CV requires at least five groups")
    rows, fold_scores = [], []
    splitter = GroupKFold(5)
    for fold, (train, test) in enumerate(splitter.split(data, groups=data.spatial_group), 1):
        prediction, score = evaluate(data, train, test)
        part = data.iloc[test][["target_raw", "spatial_group", "year", "month"]].copy()
        part["row_id"], part["fold"], part["prediction"] = test, fold, prediction
        rows.append(part)
        fold_scores.append({"fold": fold, **score})
    oof = pd.concat(rows).sort_values("row_id")
    scores = {"spatial_5fold_pooled": metrics(oof.target_raw, oof.prediction)}
    train, test = train_test_split(np.arange(len(data)), test_size=0.2, random_state=42)
    _, scores["random_80_20"] = evaluate(data, train, test)
    train = np.flatnonzero(data.year.lt(2023))
    test = np.flatnonzero(data.year.eq(2023))
    if len(train) and len(test) >= 2:
        _, scores["holdout_2023"] = evaluate(data, train, test)
    model = new_model().fit(data[FEATURES], np.log1p(data.target_raw))
    joblib.dump({"model": model, "features": FEATURES, "target_transform": "log1p"}, output / "rf.joblib")
    oof.to_csv(output / "spatial_oof.csv", index=False)
    pd.DataFrame(fold_scores).to_csv(output / "fold_metrics.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--input", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train_model(args.input, args.output)
    else:
        pack = joblib.load(args.model)
        frame = pd.read_csv(args.input)
        data = prepare(frame, training=False)
        data["prediction"] = np.expm1(pack["model"].predict(data[pack["features"]]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
