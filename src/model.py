"""
model.py — Model definitions and Optuna hyperparameter optimisation.

Provides:
  - build_models(best_params)  : returns dict of untrained estimators
  - run_optuna(X_train, y_train, sample_weights, splits) → best_params dict
"""

import numpy as np
import optuna
from xgboost import XGBClassifier
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn import set_config

from config.config import N_OPTUNA_TRIALS, OPTUNA_FOLDS
from src.utils import walk_forward_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── XGBoost base params shared across training & HPO ─────────────────────────
_XGB_FIXED = dict(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    verbosity=0,
)


# ── Optuna objective ──────────────────────────────────────────────────────────

def run_optuna(X_train, y_train, sample_weights, train_idx) -> dict:
    """
    Run Optuna HPO (N_OPTUNA_TRIALS trials × OPTUNA_FOLDS inner folds).

    Returns the best XGBoost parameter dict (ready to pass to XGBClassifier).
    """
    inner_splits = walk_forward_splits(len(X_train), n_splits=OPTUNA_FOLDS, min_train=0.6)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 800),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 3.0),
            **_XGB_FIXED,
        }
        accs = []
        for tr, te in inner_splits:
            sw = sample_weights[train_idx][tr]
            m  = XGBClassifier(**params)
            m.fit(X_train.iloc[tr], y_train.iloc[tr], sample_weight=sw)
            accs.append(accuracy_score(y_train.iloc[te], m.predict(X_train.iloc[te])))
        return float(np.mean(accs))

    print(f"Running Optuna HPO ({N_OPTUNA_TRIALS} trials × {OPTUNA_FOLDS} inner folds)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)

    best_params = {**study.best_params, **_XGB_FIXED}
    print(f"  Best HPO accuracy : {study.best_value:.4f}")
    return best_params


# ── Model catalogue ───────────────────────────────────────────────────────────

def build_models(best_params: dict) -> dict:
    """
    Return a fresh dict of (name → untrained estimator).

    best_params : output of run_optuna().
    """
    return {
        "XGBoost_tuned": XGBClassifier(**best_params),
        "XGBoost_base": XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            **_XGB_FIXED,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            num_class=3, objective="multiclass",
            class_weight="balanced", random_state=42, verbosity=-1,
        ),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=10,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]),
    }


def build_ensemble(xgb_tuned, lgb_model) -> VotingClassifier:
    """
    Soft-voting ensemble of XGBoost_tuned + LightGBM.
    Requires sklearn metadata-routing to pass sample_weight.
    """
    set_config(enable_metadata_routing=True)
    xgb_tuned.set_fit_request(sample_weight=True)
    lgb_model.set_fit_request(sample_weight=True)
    return VotingClassifier(
        estimators=[("xgb", xgb_tuned), ("lgb", lgb_model)],
        voting="soft",
    )