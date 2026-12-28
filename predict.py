#!/usr/bin/env python3
"""Predict a gesture from landmark values with the trained best models.

Usage:
  python predict.py --task static  --values "0,0,-0.21,-0.08,..."   # 42 values
  python predict.py --task dynamic --values "0,0,0.01,0,..."        # 32 values
  python predict.py --task static  --file landmarks.csv             # one row

Static values are 21 (x, y) hand landmarks, wrist first, wrist-centred and
scale-normalised the same way as the training data. Dynamic values are
16 (x, y) fingertip positions over time, relative to the first position.
Train first with `python train.py` (the model file is not in git).
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from src.features import FEATURISERS

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["static", "dynamic"], required=True)
    ap.add_argument("--values", help="comma-separated landmark values")
    ap.add_argument("--file", help="CSV file with one row of values")
    args = ap.parse_args()

    if args.values:
        values = np.array([float(v) for v in args.values.split(",")])
    elif args.file:
        values = np.loadtxt(args.file, delimiter=",").ravel()
    else:
        ap.error("give --values or --file")

    model_path = ROOT / "results" / "best_models.joblib"
    if not model_path.exists():
        raise SystemExit("No trained model found. Run `python train.py` first.")
    bundle = joblib.load(model_path)[args.task]
    if len(values) != bundle["n_values"]:
        raise SystemExit(f"{args.task} needs {bundle['n_values']} values, "
                         f"got {len(values)}")
    X = FEATURISERS[args.task](values.reshape(1, -1))
    model, labels = bundle["model"], bundle["labels"]
    pred = labels[int(model.predict(X)[0])]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        top = np.argsort(proba)[::-1][:3]
        print("Top predictions:",
              [(labels[int(model.classes_[i])], round(float(proba[i]), 3))
               for i in top])
    print(f"Predicted {args.task} gesture: {pred}")


if __name__ == "__main__":
    main()
