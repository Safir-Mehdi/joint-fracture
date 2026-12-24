"""
Grad-CAM: Gradient-weighted Class Activation Mapping.

Highlights image regions the model focused on for its prediction.

Usage:
    from src.inference.gradcam import GradCAM

    gradcam = GradCAM(model, target_layer="auto", device="cuda")
    heatmap = gradcam.generate(image_tensor)
    # heatmap shape: (H, W), values in [0, 1]
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

class GradCAM:
    """
    Grad-CAM for a trained PyTorch model.

    Args:
        model:        nn.Module (already on device, will be set to eval mode)
        target_layer: name of target conv layer (e.g. "backbone.layer4"),
                      or "auto" to pick the last nn.Conv2d
        device:       "cuda" | "cpu"
    """
    def __init__(
        self,
        model: nn.Module,
        target_layer: str | nn.Module = "auto",
        device: str = "cuda",
    ):
        self.model = model.to(device).eval()
        self.device = device

        # ── FIX: disable in-place ReLU for backward hooks ──
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False


        # Resolve target layer
        if target_layer == "auto":
            self.target_layer = self._find_last_conv(model)
        elif isinstance(target_layer, str):
            self.target_layer = self._get_layer_by_name(model, target_layer)
        else:
            self.target_layer = target_layer

        if self.target_layer is None:
            raise ValueError(
                "Could not find target layer. "
                "Specify 'target_layer' explicitly in config or code."
            )

        # Hooks
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_hook = None
        self._backward_hook = None


    # ═══════════════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════════════
    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate Grad-CAM heatmap for one image.

        Args:
            image_tensor:  (3, H, W) or (1, 3, H, W) — already preprocessed
            target_class:  class to explain (0=fractured, 1=normal).
                           If None, uses the predicted class.

        Returns:
            heatmap: (H, W) tensor in [0, 1]
        """

        # Ensure batch dimension
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        # Register hooks
        self._register_hooks()

        try:
            logits = self.model(image_tensor)
            if isinstance(logits, tuple):
                logits = logits[0]

            # Determine target class
            if target_class is None:
                target_class = int(logits.argmax(dim=1).item())

            # Backward
            self.model.zero_grad()
            score = logits[0, target_class]
            score.backward(retain_graph=False)

            # ── Compute Grad-CAM ──
            activations = self._activations      # (1, C, h, w)
            gradients = self._gradients          # (1, C, h, w)

            # 1. Global average pool gradients → weights
            weights = gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)

            # 2. Weighted sum of activations
            cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)

            # 3. ReLU — keep only positive contributions
            cam = F.relu(cam)

            # 4. Resize to input size
            H, W = image_tensor.shape[2], image_tensor.shape[3]
            cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
            cam = cam.squeeze()   # (H, W)

            # 5. Normalize to [0, 1]
            cam_min = cam.min()
            cam_max = cam.max()
            if cam_max - cam_min > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = torch.zeros_like(cam)

            return cam.detach().cpu()
        finally:
            self._remove_hooks()

    def __call__(self, image_tensor: torch.Tensor, target_class: Optional[int] = None):
        return self.generate(image_tensor, target_class)



    # ═══════════════════════════════════════════════════════════
    # Hooks
    # ═══════════════════════════════════════════════════════════
    def _register_hooks(self):
        """Register forward + backward hooks on target layer."""
        def forward_hook(module, inp, out):
            self._activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._forward_hook = self.target_layer.register_forward_hook(forward_hook)
        self._backward_hook = self.target_layer.register_full_backward_hook(backward_hook)


    def _remove_hooks(self):
        """Clean up hooks — important for memory hygiene."""
        if self._forward_hook is not None:
            self._forward_hook.remove()
            self._forward_hook = None
        if self._backward_hook is not None:
            self._backward_hook.remove()
            self._backward_hook = None
        self._activations = None
        self._gradients = None


    # ═══════════════════════════════════════════════════════════
    # Layer discovery
    # ═══════════════════════════════════════════════════════════
    @staticmethod
    def _find_last_conv(model: nn.Module) -> Optional[nn.Module]:
        """Return the last nn.Conv2d in the model (typically last conv block)."""
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        return last_conv

    @staticmethod
    def _get_layer_by_name(model: nn.Module, name: str) -> nn.Module:
        """
        Get a submodule by dotted path.
        Example: "backbone.layer4" → model.backbone.layer4
        """

        module = model
        for part in name.split("."):
            if not hasattr(module, part):
                raise AttributeError(
                    f"Layer '{name}' not found. "
                    f"Missing part: '{part}' in {type(module).__name__}"
                )
            module = getattr(module, part)
        return module