"""
Generate a comparison table from all trained runs.

Reads experiments/run_*/metrics*.json, builds val + test comparison tables,
and saves them to results/.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --experiments-dir experiments --results-dir results

Logs go to BOTH:
    - Terminal
    - results/logs/compare_batch_YYYYMMDD_HHMMSS.log
"""

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

# ── Make `src/` importable ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.comparator import compare_all_runs
from src.utils.file_io import ensure_dir
from src.utils.logger import get_logger, close_handlers


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate comparison tables from all trained runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiments-dir", type=str, default="experiments",
                        help="Folder containing run_*/ subfolders")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Where to save comparison CSVs/MDs")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity")
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main() -> int:
    args = parse_args()

    # ── 1. Set up batch log ──
    log_dir = Path(args.results_dir) / "logs"
    ensure_dir(log_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"compare_batch_{timestamp}.log"

    close_handlers("compare_models")
    logger = get_logger("compare_models", log_file=log_file, level=args.log_level)

    # ── 2. Header ──
    logger.info("=" * 60)
    logger.info("Model Comparison")
    logger.info(f"Timestamp:  {timestamp}")
    logger.info(f"Log file:   {log_file}")
    logger.info(f"Experiments: {args.experiments_dir}")
    logger.info(f"Results:    {args.results_dir}")
    logger.info("=" * 60)

    # ── 3. Run comparator ──
    try:
        df_val, df_test = compare_all_runs(
            experiments_dir=args.experiments_dir,
            results_dir=args.results_dir,
            save=True,
        )
    except Exception as e:
        logger.error(f"❌ Comparison failed: {e}")
        logger.error(traceback.format_exc())
        close_handlers("compare_models")
        return 1

    # ── 4. Print summary ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)

    if df_val.empty and df_test.empty:
        logger.warning("⚠️  No runs found with metrics.json — nothing to compare.")
        logger.warning("   Train a model first: python scripts/train.py --model cnn_baseline")
        close_handlers("compare_models")
        return 1

    if not df_val.empty:
        logger.info(f"Validation runs: {len(df_val)} ({df_val['model_name'].nunique()} models)")
    if not df_test.empty:
        logger.info(f"Test runs:       {len(df_test)} ({df_test['model_name'].nunique()} models)")
    else:
        logger.warning("⚠️  No test metrics found (run `evaluate.py --all` first)")

    # ── 5. Output files ──
    logger.info("")
    logger.info("Saved files:")
    results_dir = Path(args.results_dir)
    for name in [
        "comparison_val.csv", "comparison_val.md",
        "comparison_test.csv", "comparison_test.md",
    ]:
        p = results_dir / name
        if p.exists():
            logger.info(f"  ✅ {p}  ({p.stat().st_size:,} bytes)")

    # ── 6. Top models ──
    if not df_test.empty:
        logger.info("")
        logger.info("Top models by test F1:")
        logger.info(f"  {'Model':<20}{'F1':>8}{'AUC':>8}{'Sens':>8}{'Spec':>8}")
        logger.info(f"  {'-' * 52}")
        from src.evaluation.comparator import _best_per_model
        best = _best_per_model(df_test)
        for _, row in best.iterrows():
            logger.info(
                f"  {row['model_name']:<20}"
                f"{row.get('f1', 0):>8.4f}"
                f"{row.get('auc', 0):>8.4f}"
                f"{row.get('sensitivity', 0):>8.4f}"
                f"{row.get('specificity', 0):>8.4f}"
            )

    # ── 7. Done ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ Comparison complete")
    logger.info(f"Log: {log_file}")
    logger.info("=" * 60)

    close_handlers("compare_models")
    return 0


# ═══════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user.")
        sys.exit(130)
    except Exception:
        print(f"\n\n❌ Failed:\n")
        traceback.print_exc()
        sys.exit(1)
