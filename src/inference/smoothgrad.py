"""
SmoothGrad: denoised gradient saliency via noise averaging.

Adds Gaussian noise to the input `n_samples` times, averages the resulting
gradients → smoother, more stable saliency map than vanilla gradients.

Usage:
    from src.inference.smoothgrad import SmoothGrad

    sg = SmoothGrad(model, n_samples=50, stdev=0.1, device="cuda")
    heatmap = sg.generate(image_tensor)
    # heatmap shape: (H, W), values in [0, 1]
"""

from typing import Optional

import torch
import torch.nn as nn

class SmoothGrad:
    """
    SmoothGrad for a trained PyTorch model.

    Args:
        model:     nn.Module (already on device, set to eval mode)
        n_samples: number of noisy copies to average
        stdev:     noise standard deviation (in normalized pixel space)
        magnitude: if True, sum |grad| across channels → (H, W)
                   if False, per-channel |grad| → (C, H, W)
        device:    "cuda" | "cpu"
    """
    def __init__(
        self,
        model: nn.Module,
        n_samples: int = 50,
        stdev: float = 0.10,
        magnitude: bool = True,
        device: str = "cuda",
    ):
        self.model = model.to(device).eval()
        self.n_samples = n_samples
        self.stdev = stdev
        self.magnitude = magnitude
        self.device = device


    # ═══════════════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════════════
    def generate(
        self,
        image_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate SmoothGrad saliency map for one image.

        Args:
            image_tensor: (3, H, W) or (1, 3, H, W) — already preprocessed
            target_class: class to explain (0=fractured, 1=normal).
                          If None, uses the predicted class on the clean input.

        Returns:
            heatmap: (H, W) tensor in [0, 1] if magnitude=True
                     (C, H, W) tensor in [0, 1] if magnitude=False
        """
        # ── 0. Validate input ──
        image_tensor = self._validate_input(image_tensor)

        # ── 1. Determine target class (on clean input) ──
        if target_class is None:
            with torch.no_grad():
                clean_logits = self.model(image_tensor.unsqueeze(0))
                if isinstance(clean_logits, tuple):
                    clean_logits = clean_logits[0]
                target_class = int(clean_logits.argmax(dim=1).item())

        # ── 2. Create noisy batch ──
        noise = torch.randn(
            self.n_samples, *image_tensor.shape,
            device=self.device,
        ) * self.stdev
        noisy_batch = image_tensor.unsqueeze(0) + noise
        noisy_batch.requires_grad_(True)

        # ── 3. Forward pass ──
        logits = self.model(noisy_batch)
        if isinstance(logits, tuple):
            logits = logits[0]
        scores = logits[:, target_class]

        # ── 4. Backward — gradients w.r.t. each noisy input ──
        self.model.zero_grad()
        scores.sum().backward()

        gradients = noisy_batch.grad
        if gradients is None:
            raise RuntimeError("Backward failed — no gradients captured.")

        # ── 5. Saliency ──
        abs_grads = gradients.abs()

        if self.magnitude:
            saliency = abs_grads.sum(dim=1).mean(dim=0)   # (H, W)
        else:
            saliency = abs_grads.mean(dim=0)              # (3, H, W)

        # ── 6. Normalize to [0, 1] ──
        saliency = self._normalize(saliency)
        return saliency.detach().cpu()

    def __call__(self, image_tensor: torch.Tensor, target_class: Optional[int] = None):
        return self.generate(image_tensor, target_class)


    # ═══════════════════════════════════════════════════════════
    # Helpers
    # ═══════════════════════════════════════════════════════════
    @staticmethod
    def _validate_input(image_tensor: torch.Tensor) -> torch.Tensor:
        """Validate 3-channel input, return (3, H, W) without batch dim."""
        if image_tensor.dim() == 4:
            if image_tensor.shape[0] != 1:
                raise ValueError(
                    f"Expected batch size 1, got {image_tensor.shape[0]}. "
                    f"Call generate() once per image."
                )
            image_tensor = image_tensor.squeeze(0)

        if image_tensor.dim() != 3:
            raise ValueError(
                f"Expected 3D tensor (3, H, W), got {image_tensor.dim()}D."
            )

        if image_tensor.shape[0] != 3:
            raise ValueError(
                f"Expected 3-channel (RGB) tensor, got {image_tensor.shape[0]} channels. "
                f"Ensure image is loaded with .convert('RGB')."
            )
        return image_tensor

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        """Min-max normalize to [0, 1]."""
        x_min = x.min()
        x_max = x.max()
        if x_max - x_min > 1e-8:
            return (x - x_min) / (x_max - x_min)
        return torch.zeros_like(x)