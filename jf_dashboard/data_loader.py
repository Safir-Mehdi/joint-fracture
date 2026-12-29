"""
Data loading for the Shiny dashboard.

Scans experiments/run_*/ and builds clean DataFrames / dicts for the UI.
Components never read files directly — they ask this module.

Public API:
    - list_runs() → list[Path]
    - load_metrics(split) → pd.DataFrame
    - load_history(run_dir) → dict
    - load_predictions(run_dir, split) → dict | None
    - get_missing_runs(split) → list[str]
    - get_best_per_model(df) → pd.DataFrame
    - refresh_cache() → None
"""

from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from src.utils.file_io import load_yaml


# ═══════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════
EXPERIMENTS_DIR = Path("experiments")
RUN_PREFIX = "run_"

# Params in millions — hardcoded map (update when adding new models)
MODEL_PARAMS = {
    "cnn_baseline":     0.4,
    "alexnet":         57.0,
    "vgg16":          134.3,
    "resnet50":        23.5,
    "densenet121":      7.0,
    "efficientnet_b3": 10.7,
    "mobilenet_v3":     4.2,
    "convnext_tiny":   27.8,
    "vit_b16":         86.1,
    "swin_tiny":       27.5,
}

# Metrics included in the leaderboard DataFrame
METRIC_COLS = [
    "accuracy", "precision", "recall", "f1",
    "auc", "sensitivity", "specificity",
    "tn", "fp", "fn", "tp", "num_samples",
]

# ═══════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════
def _read_json(path: Path) -> dict | None:
    """Read a JSON file. Return None if missing or unreadable."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def _get_model_name(run_dir: Path) -> str:
    """Read model name from config.yaml; fall back to folder name."""
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        try:
            cfg = load_yaml(cfg_path)
            return cfg.get("model", {}).get("name", "unknown")
        except Exception:
            pass
    return "unknown"

def _get_run_params(model_name: str) -> float | None:
    """Return params (millions) from the hardcoded map."""
    return MODEL_PARAMS.get(model_name)


# ═══════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════
def list_runs(experiments_dir: Path = EXPERIMENTS_DIR) -> list[Path]:
    """
    Return all run directories under experiments/.

    Returns:
        list of Path, sorted by folder name (newest timestamps last).
    """
    if not experiments_dir.exists():
        return []
    return sorted(
        p for p in experiments_dir.iterdir()
        if p.is_dir() and p.name.startswith(RUN_PREFIX)
    )

def _scan_runs(experiments_dir: Path, split: str) -> list[dict]:
    """Internal: scan all runs, collect metrics rows for one split."""
    rows = []
    for run_dir in list_runs(experiments_dir):
        metrics_path = run_dir / f"metrics_{split}.json"
        metrics = _read_json(metrics_path)
        if metrics is None:
            continue  # missing → skip

        model_name = _get_model_name(run_dir)
        row = {
            "run_id": run_dir.name,
            "model_name": model_name,
            "params_M": _get_run_params(model_name),
        }
        for col in METRIC_COLS:
            row[col] = metrics.get(col)
        rows.append(row)

    return rows

@lru_cache(maxsize=4)
def _load_metrics_cached(experiments_dir_str: str, split: str) -> pd.DataFrame:
    """Cached version of load_metrics — keyed by (dir, split)."""
    rows = _scan_runs(Path(experiments_dir_str), split)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)

def load_metrics(
    split: str = "test",
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> pd.DataFrame:
    """
    Load metrics for all runs on a given split.

    Args:
        split: "val" or "test"
        experiments_dir: root folder containing run_* dirs

    Returns:
        DataFrame — one row per run, columns:
            run_id, model_name, params_M,
            accuracy, precision, recall, f1, auc,
            sensitivity, specificity, tn, fp, fn, tp, num_samples
        Empty DataFrame if no runs have metrics for this split.
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got '{split}'")
    return _load_metrics_cached(str(experiments_dir), split).copy()

def get_missing_runs(
    split: str = "test",
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> list[str]:
    """
    Return names of runs missing metrics_<split>.json.

    Used by the UI to show a yellow banner.
    """
    missing = []
    for run_dir in list_runs(experiments_dir):
        if not (run_dir / f"metrics_{split}.json").exists():
            missing.append(run_dir.name)
    return missing

def get_best_per_model(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce a DataFrame to one row per model — best by F1.

    Args:
        df: DataFrame from load_metrics()

    Returns:
        DataFrame with one row per model_name, sorted by F1 descending.
    """
    if df.empty or "model_name" not in df.columns or "f1" not in df.columns:
        return df
    idx = df.groupby("model_name")["f1"].idxmax()
    best = df.loc[idx].sort_values("f1", ascending=False).reset_index(drop=True)
    return best

def load_history(run_dir: Path) -> dict:
    """
    Load history.json for a run (per-epoch metrics for training curves).

    Returns dict of lists: {"epoch": [...], "train_loss": [...], ...}
    Returns {} if missing.
    """
    data = _read_json(run_dir / "history.json")
    return data or {}

def load_predictions(run_dir: Path, split: str = "test") -> dict | None:
    """
    Load predictions_<split>.json for a run.

    Returns dict: {"y_true": [...], "y_pred": [...], "y_prob": [...]}
    Returns None if missing.
    """
    return _read_json(run_dir / f"predictions_{split}.json")

def refresh_cache() -> None:
    """Clear all cached DataFrames — useful when a new run is added."""
    _load_metrics_cached.cache_clear()