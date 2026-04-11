"""
train.py — Full training pipeline.

Provides:
  - train_all_models()  : walk-forward CV across all models → results dict
  - save_model()        : persist best model with joblib

Run as a script:  python -m src.train
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from config.config import MODEL_PATH, LABEL_MAP
from src.data import get_historical_data
from src.features import engineer_features, FEATURES
from src.utils import walk_forward_splits, compute_targets, get_sample_weights
from src.model import build_models, build_ensemble, run_optuna


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fit(model, X_tr, y_tr, sw):
    """Fit model; pass sample_weight only if the estimator accepts it."""
    from sklearn.pipeline import Pipeline
    if isinstance(model, Pipeline):
        model.fit(X_tr, y_tr)
    else:
        model.fit(X_tr, y_tr, sample_weight=sw)
    return model


# ── Main training function ────────────────────────────────────────────────────

def train_all_models(df: pd.DataFrame | None = None):
    """
    End-to-end training pipeline.

    1. Download / use provided historical data
    2. Engineer features
    3. Assign ATR-based targets
    4. Walk-forward CV
    5. Optuna HPO on XGBoost
    6. Train all models + ensemble
    7. Select best model
    8. Return (best_model, results_dict, X_test, y_test, y_pred, FEATURES)
    """
    # 1. Data
    if df is None:
        df = get_historical_data()

    # 2. Features
    df = engineer_features(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Features computed. Shape: {df.shape}")

    # 3. Targets
    df = compute_targets(df)
    df["sentiment_score"] = 0.0   # live sentiment injected at prediction time

    X = df[FEATURES].copy().fillna(0)
    y = df["target"].copy()
    print(f"Feature matrix: {X.shape[0]:,} × {X.shape[1]}")

    # 4. Walk-forward splits
    splits = walk_forward_splits(len(X))
    print(f"\n{len(splits)} walk-forward folds:")
    for i, (tr, te) in enumerate(splits):
        print(f"  Fold {i+1}: train={len(tr):,}  test={len(te):,}")

    train_idx, test_idx = splits[-1]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    sample_weights  = get_sample_weights(y)
    sw_train        = sample_weights[train_idx]

    # 5. HPO
    best_params = run_optuna(X_train, y_train, sample_weights, train_idx)

    # 6. Build + evaluate all models
    models  = build_models(best_params)
    results = {}
    for name, model in models.items():
        fold_accs = []
        for tr, te in splits:
            sw = sample_weights[tr]
            _fit(model, X.iloc[tr], y.iloc[tr], sw)
            fold_accs.append(accuracy_score(y.iloc[te], model.predict(X.iloc[te])))
        results[name] = {
            "fold_accs": fold_accs,
            "mean_acc":  float(np.mean(fold_accs)),
            "std_acc":   float(np.std(fold_accs)),
            "model":     model,
        }
        print(f"  {name:18s}  Acc: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")

    # Ensemble
    ensemble = build_ensemble(models["XGBoost_tuned"], models["LightGBM"])
    ensemble.fit(X_train, y_train, sample_weight=sw_train)
    ens_acc  = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"  {'Ensemble':18s}  Test Acc: {ens_acc:.4f}")

    # 7. Best model
    best_name  = max(results, key=lambda n: results[n]["mean_acc"])
    best_model = results[best_name]["model"]
    print(f"\n✅ Best model: {best_name}")

    y_pred = best_model.predict(X_test)
    return best_model, results, X_test, y_test, y_pred, test_idx, df


def save_model(model, path: str = MODEL_PATH):
    """Persist a trained model to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str = MODEL_PATH):
    """Load a previously saved model."""
    return joblib.load(path)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    best_model, results, X_test, y_test, y_pred, test_idx, df = train_all_models()
    save_model(best_model)