"""
main.py — Orchestration entry point for the BTC ML prediction system.

Usage:
  python main.py --mode train          # train and save model
  python main.py --mode predict        # single live prediction
  python main.py --mode loop           # continuous hourly predictions
  python main.py --mode dashboard      # train + render analysis dashboard
"""

import argparse
import shap
import matplotlib
matplotlib.use("Agg")

from config.config import MODEL_PATH
from src.train import train_all_models, save_model, load_model
from src.predict import realtime_predict, run_loop
from src.utils import plot_dashboard, plot_model_comparison


def main():
    parser = argparse.ArgumentParser(description="BTC ML Prediction System v2")
    parser.add_argument(
        "--mode",
        choices=["train", "predict", "loop", "dashboard"],
        default="train",
        help="Execution mode (default: train)",
    )
    args = parser.parse_args()

    if args.mode == "train":
        best_model, results, X_test, y_test, y_pred, test_idx, df = train_all_models()
        save_model(best_model)
        best_name = max(results, key=lambda n: results[n]["mean_acc"])
        plot_model_comparison(results, y_test, y_pred, best_name)

    elif args.mode == "predict":
        model     = load_model(MODEL_PATH)
        explainer = shap.TreeExplainer(model)
        realtime_predict(model, explainer)

    elif args.mode == "loop":
        model     = load_model(MODEL_PATH)
        explainer = shap.TreeExplainer(model)
        run_loop(model, explainer)

    elif args.mode == "dashboard":
        best_model, results, X_test, y_test, y_pred, test_idx, df = train_all_models()
        save_model(best_model)
        test_df = df.iloc[test_idx].copy()
        plot_dashboard(df, test_df, y_pred)
        best_name = max(results, key=lambda n: results[n]["mean_acc"])
        plot_model_comparison(results, y_test, y_pred, best_name)


if __name__ == "__main__":
    main()