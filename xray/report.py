"""Display helpers shared by the six model notebooks.

Everything here formats numbers that have already been computed. Nothing here
interprets them.
"""

import numpy as np
import pandas as pd

RATE_COLUMNS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc")


def show(obj, title: str | None = None) -> None:
    if title:
        print()
        print(title)
        print("-" * len(title))
    try:
        from IPython.display import display

        display(obj)
    except Exception:
        print(obj)


def _tidy(frame: pd.DataFrame, places: int = 4) -> pd.DataFrame:
    frame = frame.copy()
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].round(places)
    return frame


def setup(describe: str, pool, test, folds, model: str, run_id: str, scaling: str | None = None) -> None:
    print(f"{run_id}  ---  {model}")
    print(describe)
    rows = [
        {"item": "training pool images", "value": len(pool)},
        {"item": "held-out test images", "value": len(test)},
        {"item": "cross-validation folds", "value": len(folds)},
    ]
    if scaling:
        rows.append({"item": "input scaling", "value": scaling})
    try:
        import tensorflow as tf

        rows.append({"item": "GPUs visible", "value": len(tf.config.list_physical_devices("GPU"))})
    except Exception:
        pass
    show(_tidy(pd.DataFrame(rows)).set_index("item"), "Setup")


def tuning_table(results: dict, varieties: dict, chosen: str | None = None) -> pd.DataFrame:
    rows = []
    for name, metrics in results.items():
        row = {"variety": name}
        row.update({k: str(v) for k, v in varieties.get(name, {}).items()})
        row.update({k: metrics[k] for k in RATE_COLUMNS if k in metrics and metrics[k] is not None})
        rows.append(row)
    frame = _tidy(pd.DataFrame(rows)).sort_values("f1", ascending=False).reset_index(drop=True)
    if chosen is not None:
        frame.insert(0, "winner", np.where(frame["variety"] == chosen, "<<", ""))
    return frame


def folds_table(fold_metrics: list[dict], summary: dict | None = None) -> pd.DataFrame:
    rows = []
    for i, metrics in enumerate(fold_metrics):
        row = {"fold": str(i), "n": metrics["n"]}
        row.update({k: metrics[k] for k in RATE_COLUMNS if k in metrics and metrics[k] is not None})
        confusion = metrics.get("confusion", {})
        row.update({k: confusion[k] for k in ("tn", "fp", "fn", "tp") if k in confusion})
        rows.append(row)
    frame = pd.DataFrame(rows)
    if summary:
        mean = {"fold": "mean", "n": int(frame["n"].sum())}
        spread = {"fold": "std", "n": ""}
        for key, value in summary.items():
            mean[key] = value["mean"]
            spread[key] = value["std"]
        frame = pd.concat([frame, pd.DataFrame([mean, spread])], ignore_index=True)
    return _tidy(frame).fillna("").set_index("fold")


def confusion_words(metrics: dict) -> str:
    c = metrics["confusion"]
    return (
        f"{c['tp']} pneumonia films found, {c['fn']} missed.  "
        f"{c['tn']} normal films cleared, {c['fp']} wrongly flagged."
    )


def test_panel(metrics_by_label: dict, title: str = "Held-out test set") -> pd.DataFrame:
    rows = []
    for label, metrics in metrics_by_label.items():
        row = {"at": label, "threshold": round(float(metrics["threshold"]), 4), "n": metrics["n"]}
        row.update({k: metrics[k] for k in RATE_COLUMNS if k in metrics and metrics[k] is not None})
        rows.append(row)
    frame = _tidy(pd.DataFrame(rows)).set_index("at")
    show(frame, title)
    print()
    for label, metrics in metrics_by_label.items():
        print(f"  at {label}: {confusion_words(metrics)}")
    return frame


def artefacts(written: dict) -> None:
    rows = [{"artefact": name, "path": str(path)} for name, path in written.items()]
    show(pd.DataFrame(rows).set_index("artefact"), "Saved")


def _self_check() -> None:
    metrics = {
        "n": 10,
        "threshold": 0.5,
        "accuracy": 0.8,
        "precision": 0.75,
        "recall": 1.0,
        "specificity": 0.5,
        "f1": 0.857,
        "roc_auc": 0.9,
        "pr_auc": 0.9,
        "confusion": {"tn": 2, "fp": 2, "fn": 0, "tp": 6},
    }
    words = confusion_words(metrics)
    assert "6 pneumonia films found, 0 missed" in words, words
    assert "2 wrongly flagged" in words, words

    varieties = {"a": {"view": "full"}, "b": {"view": "lung"}}
    results = {"a": dict(metrics, f1=0.9), "b": dict(metrics, f1=0.7)}
    table = tuning_table(results, varieties, chosen="a")
    assert list(table["variety"]) == ["a", "b"], table
    assert table.loc[0, "winner"] == "<<", table

    folds = [dict(metrics, n=5), dict(metrics, n=5)]
    summary = {"f1": {"mean": 0.857, "std": 0.0}}
    frame = folds_table(folds, summary)
    assert list(frame.index) == ["0", "1", "mean", "std"], frame.index
    assert frame.loc["mean", "n"] == 10, frame

    print("report self-check passed")


if __name__ == "__main__":
    _self_check()
