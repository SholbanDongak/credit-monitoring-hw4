import json
import os

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from catboost import CatBoostClassifier

from evidently import Report, Dataset, DataDefinition, BinaryClassification
from evidently.presets import DataDriftPreset

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
    demographic_parity_difference,
    equalized_odds_difference,
)

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

RANDOM_STATE = 42
PUSHGATEWAY = os.getenv("PUSHGATEWAY", "localhost:9091")


def load_credit_g() -> pd.DataFrame:
    bunch = fetch_openml("credit-g", version=1, as_frame=True)
    df = bunch.frame.copy()
    df["target"] = (df["class"].astype(str).str.lower() == "good").astype(int)
    ps = df["personal_status"].astype(str).str.upper()
    df["sex"] = np.where(
        ps.str.contains("FEMALE|A92|A95", regex=True), "female", "male"
    )
    df = df.drop(columns=["class", "personal_status"])
    return df


def simulate_drift(reference, age_shift=5, target_positive_rate=0.5, seed=42):
    current = reference.copy()
    current["age"] = current["age"] + age_shift

    y = current["target"].to_numpy(copy=True)
    target_n_pos = int(round(target_positive_rate * len(y)))
    current_n_pos = int(y.sum())
    rng = np.random.default_rng(seed)

    if target_n_pos > current_n_pos:
        candidates = np.flatnonzero(y == 0)
        n_flip = min(target_n_pos - current_n_pos, len(candidates))
        flip_idx = rng.choice(candidates, size=n_flip, replace=False)
        y[flip_idx] = 1
    elif target_n_pos < current_n_pos:
        candidates = np.flatnonzero(y == 1)
        n_flip = min(current_n_pos - target_n_pos, len(candidates))
        flip_idx = rng.choice(candidates, size=n_flip, replace=False)
        y[flip_idx] = 0

    current["target"] = y
    return current


def compute_fairness(df, y_pred):
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "f1": lambda yt, yp: f1_score(yt, yp, pos_label=1, zero_division=0),
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=df["target"],
        y_pred=y_pred,
        sensitive_features=df["sex"],
    )
    dpd = demographic_parity_difference(
        y_true=df["target"], y_pred=y_pred, sensitive_features=df["sex"]
    )
    eod = equalized_odds_difference(
        y_true=df["target"], y_pred=y_pred, sensitive_features=df["sex"]
    )
    return mf, {
        "demographic_parity_difference": float(dpd),
        "equalized_odds_difference": float(eod),
    }


def walk_pairs(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from walk_pairs(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk_pairs(item)


def _to_dict(obj):
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_dict(x) for x in obj]
    if hasattr(obj, "model_dump"):
        return _to_dict(obj.model_dump())
    if hasattr(obj, "dict") and not isinstance(obj, (str, int, float, bool, type(None))):
        try:
            return _to_dict(obj.dict())
        except Exception:
            return obj
    return obj


def extract_drift(snapshot):
    data = _to_dict(snapshot.dict())
    metrics = data.get("metrics", []) if isinstance(data, dict) else []

    dataset_drift = False
    drifted_share = None
    drift_by_columns = {}

    for m in metrics:
        if not isinstance(m, dict):
            continue
        name = m.get("metric_name", "") or ""
        value = m.get("value")
        config = m.get("config", {}) or {}

        if "DriftedColumnsCount" in name and isinstance(value, dict):
            share = value.get("share")
            drift_share_thr = config.get("drift_share", 0.5)
            if share is not None:
                drifted_share = float(share)
                dataset_drift = float(share) >= float(drift_share_thr)

        if "ValueDrift" in name and isinstance(value, (int, float)):
            col = config.get("column")
            thr = config.get("threshold", 0.05)
            if col is None:
                continue
            drift_detected = float(value) < float(thr)
            drift_by_columns[col] = {
                "drift_detected": drift_detected,
                "drift_score": float(value),
                "stattest_name": config.get("method", ""),
            }

    return bool(dataset_drift), drifted_share, drift_by_columns


def main():
    df = load_credit_g()
    train, test = train_test_split(
        df, test_size=0.3, random_state=RANDOM_STATE, stratify=df["target"]
    )
    features = [c for c in df.columns if c not in ("target", "sex")]
    X_train = train[features]
    y_train = train["target"]
    cat_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    model = CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, eval_metric="F1",
        random_seed=RANDOM_STATE, cat_features=cat_features, verbose=False,
    )
    model.fit(X_train, y_train)

    reference = test.copy()
    current = simulate_drift(reference)

    pred_ref = model.predict(reference[features]).ravel().astype(int)
    pred_cur = model.predict(current[features]).ravel().astype(int)
    reference["prediction"] = pred_ref
    current["prediction"] = pred_cur

    f1_ref = f1_score(reference["target"], pred_ref, pos_label=1)
    f1_cur = f1_score(current["target"], pred_cur, pos_label=1)

    print("Target distribution, reference:")
    print(reference["target"].value_counts(normalize=True))
    print("Target distribution, current:")
    print(current["target"].value_counts(normalize=True))
    print("Age mean, reference/current:", reference["age"].mean(), current["age"].mean())
    print("F1, reference/current:", f1_ref, f1_cur)

    mf_ref, fair_ref = compute_fairness(reference, pred_ref)
    mf_cur, fair_cur = compute_fairness(current, pred_cur)
    print("\nFairness by sex, current:")
    print(mf_cur.by_group)
    print("Fairness scalar, current:", fair_cur)

    num_cols = reference.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = reference.select_dtypes(exclude=["number"]).columns.tolist()

    dd = DataDefinition(
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
    )
    ref_ds = Dataset.from_pandas(reference, data_definition=dd)
    cur_ds = Dataset.from_pandas(current, data_definition=dd)

    report = Report([DataDriftPreset(drift_share=0.05)])
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)
    snapshot.save_html("evidently_drift_report.html")
    with open("evidently_drift_report.json", "w", encoding="utf-8") as f:
        json.dump(_to_dict(snapshot.dict()), f, ensure_ascii=False, indent=2, default=str)

    dataset_drift, drifted_share, drift_by_columns = extract_drift(snapshot)
    print("\nEvidently dataset drift:", dataset_drift)
    print("Share of drifted columns:", drifted_share)
    if drift_by_columns:
        print("\nDrift by columns:")
        for col, info in drift_by_columns.items():
            if not isinstance(info, dict):
                continue
            print(f"  {col}: drift={info.get('drift_detected')}, score={info.get('drift_score')}, method={info.get('stattest_name')}")

    registry = CollectorRegistry()
    f1_gauge = Gauge("model_f1_score", "F1 score", ["dataset"], registry=registry)
    f1_gauge.labels(dataset="reference").set(f1_ref)
    f1_gauge.labels(dataset="current").set(f1_cur)

    f1_by_sex = Gauge("model_f1_score_by_sex", "F1 by sex", ["dataset", "sex"], registry=registry)
    for sex_value, row in mf_ref.by_group.iterrows():
        f1_by_sex.labels(dataset="reference", sex=str(sex_value)).set(float(row["f1"]))
    for sex_value, row in mf_cur.by_group.iterrows():
        f1_by_sex.labels(dataset="current", sex=str(sex_value)).set(float(row["f1"]))

    fairness_gauge = Gauge("model_fairness_gap", "Fairness gap", ["metric"], registry=registry)
    for metric_name, value in fair_cur.items():
        fairness_gauge.labels(metric=metric_name).set(value)

    drift_gauge = Gauge("model_data_drift_detected", "Dataset drift 1/0", registry=registry)
    drift_gauge.set(1 if dataset_drift else 0)

    push_to_gateway(PUSHGATEWAY, job="credit_model_monitoring", registry=registry)
    print(f"\nMetrics pushed to Pushgateway: {PUSHGATEWAY}")


if __name__ == "__main__":
    main()
