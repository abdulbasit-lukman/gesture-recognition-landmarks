#!/usr/bin/env python3
"""Train static-posture and dynamic-motion gesture classifiers.

Writes results/metrics.json, SVG figures, and the best model per task
(results/best_models.joblib, gitignored). Two evaluations per task:

- stratified random 70/15/15 split (the headline, optimistic number)
- ordered-block holdout: last 15% of each class block in file order
  (stricter; rows look like consecutive frames, so random rows leak
  near-duplicates between train and test)

No subject/session IDs exist in the dataset, so neither split estimates
performance on a new person. See README limitations.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import load_task, ordered_block_split, random_split
from src.features import CONNECTIONS, FEATURISERS

ROOT = Path(__file__).parent
SEED = 42


def make_models(smoke=False):
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(C=10, gamma="scale")),
        "Random Forest": RandomForestClassifier(
            n_estimators=60 if smoke else 200, n_jobs=2, random_state=SEED),
    }


def evaluate(models, X, y, splits):
    """Fit every model on train indices; score val and test. Returns
    (results dict, fitted dict)."""
    tr, va, te = splits
    results, fitted = {}, {}
    for name, model in models.items():
        model.fit(X[tr], y[tr])
        va_pred, te_pred = model.predict(X[va]), model.predict(X[te])
        results[name] = {
            "val_accuracy": round(float(accuracy_score(y[va], va_pred)), 4),
            "val_macro_f1": round(float(f1_score(y[va], va_pred, average="macro")), 4),
            "test_accuracy": round(float(accuracy_score(y[te], te_pred)), 4),
            "test_macro_f1": round(float(f1_score(y[te], te_pred, average="macro")), 4),
        }
        fitted[name] = (model, te_pred)
        print(f"  {name}: {results[name]}")
    return results, fitted


def run_task(task, smoke=False):
    print(f"== {task} ==")
    X_raw, y, labels = load_task(task)
    if smoke:
        rng = np.random.default_rng(SEED)
        keep = np.concatenate([
            rng.choice(np.where(y == c)[0], size=300, replace=False)
            for c in range(len(labels))])
        keep.sort()
        # keep file order within class so the block split still works
        X_raw, y = X_raw[keep], y[keep]
    X = FEATURISERS[task](X_raw)
    print(f"{len(y)} rows, {X_raw.shape[1]} raw values -> {X.shape[1]} features, "
          f"classes {labels}")

    splits = {"random": random_split(y, SEED), "ordered_block": ordered_block_split(y)}
    task_metrics = {
        "rows": int(len(y)),
        "classes": labels,
        "class_counts": {labels[c]: int((y == c).sum()) for c in range(len(labels))},
        "raw_values_per_row": int(X_raw.shape[1]),
        "engineered_features": int(X.shape[1]),
        "split_sizes": {k: {"train": int(len(v[0])), "val": int(len(v[1])),
                            "test": int(len(v[2]))} for k, v in splits.items()},
    }
    fitted_by_split = {}
    for split_name, idx in splits.items():
        print(f"- {split_name} split, engineered features")
        results, fitted = evaluate(make_models(smoke), X, y, idx)
        task_metrics[split_name] = results
        fitted_by_split[split_name] = fitted

    # Ablation: raw coordinates only, random split, two model families
    print("- random split, raw coordinates only (ablation)")
    raw_models = {k: v for k, v in make_models(smoke).items()
                  if k in ("Logistic Regression", "SVM (RBF)")}
    raw_results, _ = evaluate(raw_models, X_raw, y, splits["random"])
    task_metrics["random_raw_only"] = raw_results

    best_name = max(task_metrics["random"],
                    key=lambda n: task_metrics["random"][n]["val_macro_f1"])
    best_model, te_pred = fitted_by_split["random"][best_name]
    te = splits["random"][2]
    report = classification_report(y[te], te_pred, target_names=labels,
                                   output_dict=True, zero_division=0)
    task_metrics["best_model_by_random_val_macro_f1"] = best_name
    task_metrics["best_random_test_per_class"] = {
        c: {k: round(float(report[c][k]), 4)
            for k in ("precision", "recall", "f1-score", "support")}
        for c in labels}
    print(f"Best ({task}): {best_name} "
          f"random test macro-F1 {task_metrics['random'][best_name]['test_macro_f1']}, "
          f"ordered-block test macro-F1 "
          f"{task_metrics['ordered_block'][best_name]['test_macro_f1']}")
    bundle = {"model": best_model, "labels": labels,
              "n_values": int(X_raw.shape[1])}
    return task_metrics, bundle, (X_raw, y, labels, te_pred, te)


def figures(all_metrics, artefacts):
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    tasks = list(all_metrics)

    # Confusion matrices for the best model per task (random-split test)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, task in zip(axes, tasks):
        _, y, labels, te_pred, te = artefacts[task]
        cm = confusion_matrix(y[te], te_pred, labels=range(len(labels)))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="left")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"{task}: {all_metrics[task]['best_model_by_random_val_macro_f1']}"
                     f" (random-split test, n={len(te)})")
    fig.tight_layout(); fig.savefig(fig_dir / "confusion_matrices.svg"); plt.close(fig)

    # Per-class F1
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, task in zip(axes, tasks):
        per = all_metrics[task]["best_random_test_per_class"]
        ax.bar(list(per), [per[c]["f1-score"] for c in per], color="#2563eb")
        ax.set_ylim(0, 1.05); ax.set_ylabel("F1"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{task} per-class F1 (best model, random-split test)")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(fig_dir / "per_class_f1.svg"); plt.close(fig)

    # Class balance
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, task in zip(axes, tasks):
        counts = all_metrics[task]["class_counts"]
        ax.bar(list(counts), list(counts.values()), color="#0e7490")
        ax.set_ylabel("Samples"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{task} class balance (full dataset)")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(fig_dir / "class_balance.svg"); plt.close(fig)

    # Random vs ordered-block macro-F1: the leakage check
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, task in zip(axes, tasks):
        models = list(all_metrics[task]["random"])
        x = np.arange(len(models)); w = 0.38
        ax.bar(x - w / 2, [all_metrics[task]["random"][m]["test_macro_f1"]
                           for m in models], w, label="Random split")
        ax.bar(x + w / 2, [all_metrics[task]["ordered_block"][m]["test_macro_f1"]
                           for m in models], w, label="Ordered-block holdout")
        ax.set_xticks(x, models, rotation=20, ha="right")
        ax.set_ylabel("Test macro-F1"); ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3); ax.legend()
        ax.set_title(f"{task}: random vs ordered-block test macro-F1")
    fig.tight_layout(); fig.savefig(fig_dir / "split_comparison.svg"); plt.close(fig)

    # Examples: one static skeleton per posture, one trajectory per motion
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    X_raw, y, labels, _, _ = artefacts["static"]
    for ax, c in zip(axes[0], range(len(labels))):
        row = X_raw[np.where(y == c)[0][0]].reshape(21, 2)
        for a, b in CONNECTIONS:
            ax.plot([row[a, 0], row[b, 0]], [-row[a, 1], -row[b, 1]], "o-", ms=3, lw=1)
        ax.set_title(f"static: {labels[c]}"); ax.set_aspect("equal"); ax.axis("off")
    X_raw, y, labels, _, _ = artefacts["dynamic"]
    for ax, c in zip(axes[1], range(len(labels))):
        # median-length trajectory of the class, so 'Stop' is not an outlier
        rows = X_raw[y == c].reshape(-1, 16, 2)
        path_len = np.linalg.norm(np.diff(rows, axis=1), axis=2).sum(axis=1)
        traj = rows[np.argsort(path_len)[len(rows) // 2]]
        ax.plot(traj[:, 0], -traj[:, 1], "o-", ms=3, lw=1)
        ax.plot(traj[0, 0], -traj[0, 1], "go", ms=7, label="start")
        ax.plot(traj[-1, 0], -traj[-1, 1], "ro", ms=7, label="end")
        ax.set_title(f"dynamic: {labels[c]}"); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Example inputs: static hand skeletons (top) and dynamic "
                 "fingertip trajectories (bottom)")
    fig.tight_layout(); fig.savefig(fig_dir / "landmark_examples.svg"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="small subset, verifies the pipeline end to end")
    args = ap.parse_args()

    all_metrics, bundles, artefacts = {}, {}, {}
    for task in ("static", "dynamic"):
        metrics, bundle, artefact = run_task(task, smoke=args.smoke)
        all_metrics[task] = metrics
        bundles[task] = bundle
        artefacts[task] = artefact

    out = {"dataset": "Vera Morales & Perafan Ledezma (2026), Hand Gesture "
                      "Recognition Dataset: Static & Dynamic Landmarks, "
                      "Zenodo, CC BY 4.0, doi:10.5281/zenodo.20032888",
           "seed": SEED, "smoke_run": args.smoke, "tasks": all_metrics}
    (ROOT / "results").mkdir(exist_ok=True)
    name = "metrics_smoke.json" if args.smoke else "metrics.json"
    (ROOT / "results" / name).write_text(json.dumps(out, indent=2))
    if not args.smoke:
        joblib.dump(bundles, ROOT / "results" / "best_models.joblib")
        figures(all_metrics, artefacts)
    print(f"Wrote results/{name}")


if __name__ == "__main__":
    main()
