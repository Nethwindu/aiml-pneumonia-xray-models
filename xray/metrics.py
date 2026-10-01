import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import paths


def evaluate(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, y_score)) if both_classes else None,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def summarise_folds(fold_metrics: list[dict]) -> dict:
    keys = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc")
    summary = {}
    for key in keys:
        values = [m[key] for m in fold_metrics if m.get(key) is not None]
        if values:
            summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")


VERSION = "v2"


def run_dir(run_id: str) -> Path:
    directory = paths.results_root() / "outputs" / "models" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def save_run(
    run_id: str,
    model: str,
    variety: str,
    evaluation: str,
    metrics: dict,
    preprocessing: dict,
    hyperparameters: dict,
    notes: str = "",
    version: str = VERSION,
    record_type: str = "run",
) -> Path:
    directory = run_dir(run_id)
    stamp = _stamp()
    record = {
        "run_id": run_id,
        "model": model,
        "variety": variety,
        "evaluation": evaluation,
        "version": version,
        "record_type": record_type,
        "metrics": metrics,
        "preprocessing": preprocessing,
        "hyperparameters": hyperparameters,
        "notes": notes,
        "saved_at": stamp,
    }
    path = directory / f"{stamp}_{_slug(model)}_{_slug(variety)}_{_slug(evaluation)}.json"
    path.write_text(json.dumps(record, indent=2, default=str))
    return path


def save_tuning(
    run_id: str,
    model: str,
    varieties: dict,
    results: dict,
    chosen: str,
    notes: str = "",
    version: str = VERSION,
) -> Path:
    directory = run_dir(run_id)
    stamp = _stamp()
    record = {
        "run_id": run_id,
        "model": model,
        "version": version,
        "record_type": "tuning",
        "chosen": chosen,
        "varieties": {name: {k: str(v) for k, v in spec.items()} for name, spec in varieties.items()},
        "results": results,
        "notes": notes,
        "saved_at": stamp,
    }
    path = directory / f"{stamp}_{_slug(model)}_tuning.json"
    path.write_text(json.dumps(record, indent=2, default=str))
    return path


def save_scores(run_id: str, name: str, scores: np.ndarray, index: np.ndarray) -> Path:
    directory = run_dir(run_id)
    path = directory / f"scores_{_slug(name)}.npy"
    np.save(path, np.asarray(scores, dtype=np.float32))
    np.save(directory / f"index_{_slug(name)}.npy", np.asarray(index, dtype=np.int64))
    return path


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray, objective: str = "youden") -> dict:
    """Pick a decision threshold from out-of-fold scores. Never call this on test scores."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    if objective == "youden":
        best = int(np.argmax(tpr - fpr))
        threshold = float(thresholds[best])
    elif objective == "f1":
        grid = np.unique(np.round(y_score, 4))
        scores = [f1_score(y_true, (y_score >= t).astype(int), zero_division=0) for t in grid]
        threshold = float(grid[int(np.argmax(scores))])
    else:
        raise ValueError(f"unknown objective {objective!r}")
    threshold = float(min(max(threshold, 0.0), 1.0))
    return {"objective": objective, "threshold": threshold, "chosen_on": "out-of-fold CV scores"}


def threshold_sweep(y_true: np.ndarray, y_score: np.ndarray, thresholds: dict) -> pd.DataFrame:
    rows = []
    for label, threshold in thresholds.items():
        m = evaluate(y_true, y_score, threshold)
        rows.append({
            "threshold": label,
            "value": round(float(threshold), 4),
            "recall": m["recall"],
            "specificity": m["specificity"],
            "precision": m["precision"],
            "f1": m["f1"],
            "accuracy": m["accuracy"],
        })
    return pd.DataFrame(rows)


def load_runs(
    root: Path | None = None,
    version: str | None = VERSION,
    record_type: str | None = "run",
) -> pd.DataFrame:
    root = root or paths.results_root() / "outputs" / "models"
    rows = []
    for path in sorted(Path(root).rglob("*.json")):
        record = json.loads(path.read_text())
        if version is not None and record.get("version", "v1") != version:
            continue
        if record_type is not None and record.get("record_type", "run") != record_type:
            continue
        flat = {k: v for k, v in record.items() if k not in ("metrics", "preprocessing", "hyperparameters")}
        metrics = record.get("metrics", {})
        if "summary" in metrics:
            flat.update({f"{k}_mean": v["mean"] for k, v in metrics["summary"].items()})
            flat.update({f"{k}_std": v["std"] for k, v in metrics["summary"].items()})
        else:
            flat.update({k: v for k, v in metrics.items() if isinstance(v, (int, float)) or v is None})
        flat["preprocessing"] = json.dumps(record.get("preprocessing", {}), sort_keys=True)
        flat["hyperparameters"] = json.dumps(record.get("hyperparameters", {}), sort_keys=True)
        flat["file"] = str(path)
        rows.append(flat)
    return pd.DataFrame(rows)


def plot_confusion(metrics: dict, title: str, path: Path | None = None):
    import matplotlib.pyplot as plt

    c = metrics["confusion"]
    matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["NORMAL", "PNEUMONIA"])
    ax.set_yticks([0, 1], ["NORMAL", "PNEUMONIA"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, title: str, path: Path | None = None):
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot(fpr, tpr, label=f"AUC {roc_auc_score(y_true, y_score):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="lower right")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


def plot_threshold(y_true: np.ndarray, y_score: np.ndarray, chosen: float, title: str, path: Path | None = None):
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    grid = np.linspace(0.01, 0.99, 99)
    recall, specificity = [], []
    for t in grid:
        m = evaluate(y_true, y_score, float(t))
        recall.append(m["recall"])
        specificity.append(m["specificity"])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(grid, recall, label="recall (pneumonia found)")
    ax.plot(grid, specificity, label="specificity (normals cleared)")
    ax.axvline(0.5, linestyle=":", color="grey", label="default 0.5")
    ax.axvline(chosen, linestyle="--", color="crimson", label=f"chosen {chosen:.3f}")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=9)
    ax.legend(loc="lower center", fontsize=7)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig
