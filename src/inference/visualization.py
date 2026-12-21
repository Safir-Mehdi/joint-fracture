"""
Publication-grade visualization utilities for XAI attribution heatmaps.

Generates clean, clinical 3-panel figures (Original X-ray | Attribution Map |
Thresholded Overlay) with colorbar and prediction metadata.

For Grad-CAM (which tends to be coarse/blocky), pass blur_radius=2.0;
For SmoothGrad (which is already fine-grained), leave blur_radius=0.0.

Usage:
    from src.inference.visualization import plot_explanation

    fig = plot_explanation(
        original_img,
        heatmap,
        model_name="Swin-Tiny",
        method="SmoothGrad",
        pred_label="Fractured",
        true_label="Fractured",
        confidence=0.964,
        save_path="outputs/xai/swin_sample_01.png",
    )
"""

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter

from src.utils.file_io import ensure_dir
from src.data.preprocessing import load_data_stats # put this function into utils dir (latter)

ImageInput = Union[Image.Image, torch.Tensor, np.ndarray]
ArrayInput = Union[torch.Tensor, np.ndarray]

# IMAGENET_MEAN = (0.485, 0.456, 0.406)
# IMAGENET_STD = (0.229, 0.224, 0.225)

CONFIG_PATH = "configs/base_config.yaml"
_MEAN, _STD = load_data_stats(config_path=CONFIG_PATH)

def _to_numpy_rgb(
    image: ImageInput,
    mean: Optional[Sequence[float]] = _MEAN,
    std: Optional[Sequence[float]] = _STD,
) -> np.ndarray:
    """Convert PIL Image, Tensor, or ndarray to float32 RGB array (H, W, 3) in [0, 1]."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float().numpy()
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got {arr.shape[0]}.")
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
    
    elif isinstance(image, np.ndarray):
        arr = image.astype(np.float32)

    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    # Un-normalize if tensor appears standardized (values outside)
    if arr.min() < 0.0 or arr.max() > 1.0:
        if mean is not None and std is not None:
            mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
            std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
            arr = arr * std_arr + mean_arr
        else:
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

    return np.clip(arr, 0.0, 1.0)

def _prepare_heatmap(
    heatmap: ArrayInput,
    target_size: tuple[int, int],
    blur_radius: float = 0.0,
) -> np.ndarray:
    """Normalize heatmap to [0, 1] and smoothly resize to (H, W)."""
    if isinstance(heatmap, torch.Tensor):
        hm = heatmap.detach().cpu().float().numpy()
    else:
        hm = np.asarray(heatmap, dtype=np.float32)

    hm = np.squeeze(hm)
    if hm.ndim == 3:
        hm = hm.mean(axis=0) if hm.shape[0] == 3 else hm.mean(axis=-1)
    if hm.ndim != 2:
        raise ValueError(f"Expected 2D heatmap, got shape {hm.shape}.")

    # Normalize to [0, 1]
    hm_min, hm_max = float(hm.min()), float(hm.max())
    if hm_max - hm_min > 1e-8:
        hm = (hm - hm_min) / (hm_max - hm_min)
    else:
        hm = np.zeros_like(hm, dtype=np.float32)

    H, W = target_size
    if hm.shape != (H, W) or blur_radius > 0.0:
        hm_pil = Image.fromarray((hm * 255.0).astype(np.uint8), mode="L")
        if hm.shape != (H, W):
            hm_pil = hm_pil.resize((W, H), Image.Resampling.BICUBIC)
        if blur_radius > 0.0:
            hm_pil = hm_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        hm = np.asarray(hm_pil, dtype=np.float32) / 255.0

    return np.clip(hm, 0.0, 1.0)

def overlay_heatmap(
    original_img: ImageInput,
    heatmap: ArrayInput,
    alpha: float = 0.55,
    colormap: str = "inferno",
    threshold: float = 0.15,
    blur_radius: float = 0.0,
) -> np.ndarray:
    """
    Blend a saliency heatmap onto an X-ray image with adaptive transparency.

    Low-attribution regions below `threshold` remain transparent so bone
    structures stay sharp and unobstructed.
    """
    img_arr = _to_numpy_rgb(original_img)
    H, W = img_arr.shape[:2]
    hm = _prepare_heatmap(heatmap, target_size=(H, W), blur_radius=blur_radius)

    cmap = plt.get_cmap(colormap)
    hm_rgb = cmap(hm)[..., :3].astype(np.float32)

    # Adaptive per-pixel alpha: fades smoothly to 0 below `threshold`
    if threshold > 0.0:
        weight = np.clip((hm - threshold) / (1.0 - threshold + 1e-8), 0.0, 1.0)
        pixel_alpha = (alpha * weight)[..., None]
    else:
        pixel_alpha = alpha

    overlay = (1.0 - pixel_alpha) * img_arr + pixel_alpha * hm_rgb
    return np.clip(overlay, 0.0, 1.0)

def plot_explanation(
    original_img: ImageInput,
    heatmap: ArrayInput,
    model_name: str = "Model",
    method: str = "SmoothGrad",
    pred_label: Optional[str] = None,
    true_label: Optional[str] = None,
    confidence: Optional[float] = None,
    alpha: float = 0.55,
    colormap: str = "inferno",
    threshold: float = 0.15,
    blur_radius: float = 0.0,
    dpi: int = 300,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Create a publication-ready 3-panel XAI figure with colorbar.

    Panels:
        1. Original X-ray
        2. Normalized Attribution Heatmap (with [0, 1] colorbar)
        3. Anatomy-Preserving Overlay
    """
    img_arr = _to_numpy_rgb(original_img)
    H, W = img_arr.shape[:2]
    hm_arr = _prepare_heatmap(heatmap, target_size=(H, W), blur_radius=blur_radius)
    overlay_arr = overlay_heatmap(
        img_arr,
        hm_arr,
        alpha=alpha,
        colormap=colormap,
        threshold=threshold,
        blur_radius=0.0,  # Already smoothed above
    )

    fig = plt.figure(figsize=(13.2, 4.6), facecolor="white")
    gs = gridspec.GridSpec(
        1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.08
    )

    ax_orig = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])
    ax_over = fig.add_subplot(gs[2])
    ax_cbar = fig.add_subplot(gs[3])

    # Build informative header
    title = f"{model_name}  |  {method}"
    meta_parts = []
    if true_label is not None:
        meta_parts.append(f"Ground Truth: {true_label}")
    if pred_label is not None:
        pred_str = f"Prediction: {pred_label}"
        if confidence is not None:
            pct = confidence * 100.0 if confidence <= 1.0 else confidence
            pred_str += f" ({pct:.1f}%)"
        meta_parts.append(pred_str)

    if meta_parts:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99, color="#111827")
        fig.text(
            0.5, 0.915, "   •   ".join(meta_parts),
            ha="center", va="center", fontsize=10.5, color="#374151",
        )
        top_margin = 0.85
    else:
        fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.96, color="#111827")
        top_margin = 0.88

    panels = [
        (ax_orig, img_arr, "Original X-ray", None),
        (ax_heat, hm_arr, "Attribution Map", colormap),
        (ax_over, overlay_arr, "Clinical Overlay", None),
    ]

    im_heat = None
    for ax, data, subtitle, cmap_name in panels:
        im = ax.imshow(
            data,
            cmap=cmap_name,
            vmin=0.0 if cmap_name else None,
            vmax=1.0 if cmap_name else None,
        )
        if cmap_name:
            im_heat = im
        ax.set_title(subtitle, fontsize=11, fontweight="semibold", pad=8, color="#1F2937")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#D1D5DB")
            spine.set_linewidth(0.8)

    # Colorbar matched to Attribution Map
    cbar = fig.colorbar(im_heat, cax=ax_cbar)
    cbar.set_label("Normalized Importance", fontsize=9.5, color="#374151", labelpad=8)
    cbar.ax.tick_params(labelsize=8.5, colors="#374151")
    cbar.outline.set_edgecolor("#D1D5DB")
    cbar.outline.set_linewidth(0.8)

    fig.subplots_adjust(left=0.02, right=0.93, bottom=0.04, top=top_margin)

    if save_path is not None:
        save_path = Path(save_path)
        ensure_dir(save_path.parent)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig