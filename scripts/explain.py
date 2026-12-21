"""
Generate XAI explanations (Grad-CAM / SmoothGrad) for trained models.

Modes:
    1. Auto-sample (default): 2 random images from normal + 2 from fractured (test set)
    2. Single image: --image <path>
    3. Folder: --folder <path>

Usage:
    # Default: 2 normal + 2 fractured random samples
    python scripts/explain.py --run-dir experiments/run_xxx_resnet50

    # Custom count per class e.g 5
    python scripts/explain.py --run-dir experiments/run_xxx_resnet50 --n-per-class 5

    # Specific image (user-provided)
    python scripts/explain.py --run-dir experiments/run_xxx_resnet50 --image path/to/img.png

    # Specific folder (user-provided)
    python scripts/explain.py --run-dir experiments/run_xxx_resnet50 --folder data/raw/test/1
"""

import argparse
import random
import sys
import traceback
from pathlib import Path

# ── Make src/ importable ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.inference.predictor import Predictor
from src.inference.explainer import Explainer
from src.inference.visualization import plot_explanation
from src.utils.file_io import ensure_dir, load_yaml
from src.utils.logger import get_logger, close_handlers


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate XAI explanations for trained fracture-classification models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run-dir", type=str, required=True,
                        help="Path to a trained run folder")

    input_group = parser.add_mutually_exclusive_group(required=False)

    input_group.add_argument("--image", type=str, default=None,
                             help="Path to a single image file")
    input_group.add_argument("--folder", type=str, default=None,
                             help="Path to a folder of images")
    parser.add_argument("--test-dir", type=str, default="data/raw/test",
                        help="Test set folder (for auto-sample mode)")
    parser.add_argument("--n-per-class", type=int, default=2,
                        help="Number of random images per class in auto-sample mode")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible auto-sampling")
    parser.add_argument("--method", type=str, default=None,
                        choices=["gradcam", "smoothgrad"],
                        help="XAI method (default: from config)")
    parser.add_argument("--target-class", type=int, default=None,
                        choices=[0, 1],
                        help="Target class to explain (0=normal, 1=fractured)")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"],
                        help="Device (default: auto)")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Output directory (default: results/figures/xai/<method>/)")
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════
def _infer_true_label(image_path: Path) -> str | None:
    """Infer ground truth from folder name (0 → Normal, 1 → Fractured)."""
    parent = image_path.parent.name.lower()
    if parent == "0":
        return "Normal"
    if parent == "1":
        return "Fractured"
    return None

def _collect_images(args, logger) -> list[Path]:
    """
    Return list of image paths.

    Priority:
        1. --image → single file
        2. --folder → all images in folder
        3. (default) → auto-sample N random per class from test_dir/{0, 1}
    """
    # ── Mode 1: Single image ──
    if args.image:
        p = Path(args.image)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        return [p]

    # ── Mode 2: User folder ──
    if args.folder:
        folder = Path(args.folder)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")
        imgs = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not imgs:
            raise FileNotFoundError(f"No images found in: {folder}")
        return imgs

    # ── Mode 3: Auto-sample (default) ──
    logger.info(f"Auto-sample mode: {args.n_per_class} image(s) per class "
                f"from {args.test_dir} (seed={args.seed})")
    rng = random.Random(args.seed)
    test_dir = Path(args.test_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"Test dir not found: {test_dir}")

    paths: list[Path] = []
    for cls_dir_name, cls_human in [("0", "Normal"), ("1", "Fractured")]:
        cls_dir = test_dir / cls_dir_name
        if not cls_dir.exists():
            logger.warning(f"Class folder missing: {cls_dir}")
            continue
        imgs = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not imgs:
            logger.warning(f"No images in: {cls_dir}")
            continue

        n = min(args.n_per_class, len(imgs))
        chosen = rng.sample(imgs, n) if n < len(imgs) else imgs
        logger.info(f"  Sampled {n} {cls_human} image(s)")
        paths.extend(chosen)

    if not paths:
        raise FileNotFoundError(f"No images found in {test_dir}/{{0,1}}")

    return paths


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
def main() -> int:
    args = parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    # ── Logger ──
    log_dir = run_dir / "logs"
    ensure_dir(log_dir)
    close_handlers("explain_script")
    logger = get_logger("explain_script", log_file=log_dir / "explain.log")

    logger.info("=" * 60)
    logger.info(f"XAI Explanation")
    logger.info(f"Run dir: {run_dir}")
    logger.info("=" * 60)

    # ── Collect images ──
    image_paths = _collect_images(args, logger)
    logger.info(f"Images to process: {len(image_paths)}")

    # ── Load predictor ──
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    predictor = Predictor.from_run_dir(run_dir, device=device)
    logger.info(f"Predictor loaded. Model: {predictor.model}")

    # ── Model name ──
    cfg = load_yaml(run_dir / "config.yaml")
    model_name = cfg["model"]["name"]

    # ── Explainer ──
    explainer = Explainer(predictor.model, device=device)
    method = args.method or explainer.cfg.get("default_method", "gradcam")
    logger.info(f"XAI method: {method}")

    # ── Blur radius: 2.0 for Grad-CAM (blocky), 0.0 for SmoothGrad ──
    blur_radius = 2.0 if method == "gradcam" else 0.0

    # ── Output dir ──
    if args.save_dir:
        save_dir = Path(args.save_dir)
    else:
        save_dir = Path("results") / "figures" / "xai" / method
    ensure_dir(save_dir)
    logger.info(f"Output dir: {save_dir}")

    # ── Process each image ──
    success, failed = 0, 0

    for idx, img_path in enumerate(image_paths, 1):
        logger.info(f"\n[{idx}/{len(image_paths)}] {img_path.name}")
        try:
            # 1. Load + preprocess
            img = Image.open(img_path).convert("RGB")
            tensor = predictor.transform(img)

            # 2. Predict
            pred = predictor.predict(img)
            logger.info(
                f"  Prediction: {pred['predicted_label']} "
                f"({pred['confidence'] * 100:.2f}%)"
            )

            # 3. Explain
            heatmap = explainer.explain(
                tensor,
                method=method,
                target_class=args.target_class,
            )
            logger.info(f"  Heatmap: shape={tuple(heatmap.shape)}, "
                        f"range=[{heatmap.min():.2f}, {heatmap.max():.2f}]")

            # 4. Visualize + save
            true_label = _infer_true_label(img_path)
            out_path = save_dir / f"{model_name}_{img_path.stem}.png"

            plot_explanation(
                original_img=img,
                heatmap=heatmap,
                model_name=model_name,
                method=method.capitalize(),
                pred_label=pred["predicted_label"].capitalize(),
                true_label=true_label,
                confidence=pred["confidence"],
                blur_radius=blur_radius,
                save_path=out_path,
            )

            logger.info(f"  Saved: {out_path}")
            success += 1

        except Exception as e:
            logger.error(f"  ❌ Failed: {e}")
            logger.error(traceback.format_exc())
            failed += 1
    
    # ── Summary ──
    logger.info("\n" + "=" * 60)
    logger.info(f"Done: {success} succeeded, {failed} failed")
    logger.info(f"Output dir: {save_dir}")
    logger.info("=" * 60)

    close_handlers("explain_script")
    return 0 if failed == 0 else 1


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
        print("\n\n❌ Failed:\n")
        traceback.print_exc()
        sys.exit(1)