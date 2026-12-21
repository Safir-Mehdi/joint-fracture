"""
Unified Explainer for XAI methods.

Wraps Grad-CAM and SmoothGrad into a single, easy-to-use interface
that reads parameters from configs/xai/default_xai.yaml.

Usage:
    from src.inference.explainer import Explainer

    # Assuming you have a model and an image tensor
    explainer = Explainer(model, device="cuda")
    heatmap = explainer.explain(image_tensor, method="gradcam")
"""
from pathlib import Path
from typing import Optional, Literal

import torch
import torch.nn as nn

from src.inference.gradcam import GradCAM
from src.inference.smoothgrad import SmoothGrad
from src.utils.file_io import load_yaml
from src.utils.logger import get_logger

class Explainer:
    """
    Unified wrapper for XAI methods.

    Args:
        model:  nn.Module (trained model, already on device)
        device: "cuda" | "cpu"
        config_path: path to XAI config file
    """
    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        config_path: str | Path = "configs/xai/default_xai.yaml",
    ):
        self.model = model
        self.device = device

        # Load XAI config
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"XAI config not found: {config_path}")
        self.cfg = load_yaml(config_path)

        self.logger = get_logger("explainer")
        self.logger.info(f"Explainer initialized with config: {config_path}")
        self.logger.info(f"Default method: {self.cfg.get('default_method', 'gradcam')}")


    def explain(
        self,
        image_tensor: torch.Tensor,
        method: Optional[str] = None,
        target_class: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate a heatmap using the specified XAI method.

        Args:
            image_tensor: (3, H, W) or (1, 3, H, W) — already preprocessed
            method:       "gradcam" | "smoothgrad" (defaults to config)
            target_class: class to explain (0=normal, 1=fractured).
                          If None, uses the predicted class.

        Returns:
            heatmap: (H, W) tensor in [0, 1]
        """

        # Use default method if none provided
        if method is None:
            method = self.cfg.get("default_method", "gradcam")
            
        method = method.lower()
        self.logger.info(f"Generating explanation using: {method}")

        # ── 1. Grad-CAM ──
        if method == "gradcam":
            gradcam_cfg = self.cfg.get("gradcam", {})
            
            # Handle target layer resolution
            target_layer = gradcam_cfg.get("target_layer", "auto")
            target_layer = self._resolve_target_layer(target_layer)
            
            gradcam = GradCAM(
                model=self.model,
                target_layer=target_layer,
                device=self.device,
            )
            return gradcam.generate(image_tensor, target_class=target_class)

        # ── 2. SmoothGrad ──
        elif method == "smoothgrad":
            sg_cfg = self.cfg.get("smoothgrad", {})
            smoothgrad = SmoothGrad(
                model=self.model,
                n_samples=sg_cfg.get("n_samples", 50),
                stdev=sg_cfg.get("stdev", 0.10),
                magnitude=sg_cfg.get("magnitude", True),
                device=self.device,
            )
            return smoothgrad.generate(image_tensor, target_class=target_class)

        # ── 3. Unknown ──
        else:
            raise ValueError(
                f"Unknown XAI method: '{method}'. "
                f"Available: 'gradcam', 'smoothgrad'."
            )


    def _resolve_target_layer(self, target_layer: str):
        """
        Fixes the target layer for specific models.
        If 'auto', it just returns 'auto' (GradCAM will find the last Conv2d).
        If the model is a Transformer (ViT, Swin), we might need to override it here.
        """
        if target_layer != "auto":
            return target_layer

        # Future-proofing for Transformers
        model_name = getattr(self.model, "model_name", "").lower()
        
        if "vit" in model_name:
            # ViT target layers are usually the last transformer block's norm or attn
            self.logger.warning(f"Auto-target for {model_name} may fail. Using 'auto'.")
            # Note: You can uncomment and use this if GradCAM fails on ViT:
            # return "backbone.encoder.layers.11.ln_1" 
            
        elif "swin" in model_name:
            self.logger.warning(f"Auto-target for {model_name} may fail. Using 'auto'.")
            # Note: You can uncomment and use this if GradCAM fails on Swin:
            # return "backbone.features.7"

        return target_layer