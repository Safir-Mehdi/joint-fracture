"""
Inference: load a trained model, predict on new images.

Two usage patterns:
    1. High-level — load from a run directory:
        from src.inference.predictor import Predictor
        predictor = Predictor.from_run_dir("experiments/run_xxx_resnet50")
        result = predictor.predict("data/raw/test/0/img_001.png")
        print(result["predicted_label"], result["confidence"])

    2. Low-level — bring your own model:
        predictor = Predictor(model, transform, device="cuda")
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.data.dataset import JointFractureDataset 
from src.data.preprocessing import get_base_transform
from src.models.base_model import BaseModel
from src.models.model_factory import build_model
from src.utils.file_io import load_yaml

CLASS_NAMES = JointFractureDataset.CLASS_NAMES


class Predictor:
    """
    Predict fracture class on X-ray images.

    Args:
        model:     a trained BaseModel (already on or loadable to device)
        transform: torchvision transform pipeline (resize + normalize)
        device:    "cuda" | "cpu"
    """

    def __init__(
        self,
        model: nn.Module,
        transform,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.transform = transform
        self.device = device

    # ═══════════════════════════════════════════════════════════
    # Class method — load from run dir
    # ═══════════════════════════════════════════════════════════
    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | Path,
        checkpoint_name: str = "best.pth",
        device: Optional[str] = None,
    ) -> "Predictor":
        """
        Load a trained model from a completed run.

        Args:
            run_dir:         experiments/run_xxx_<model>/
            checkpoint_name: which checkpoint in <run_dir>/checkpoints/
            device:          override device (default: cuda if available)
        """

        run_dir = Path(run_dir)
        if not run_dir.exists():
            raise FileNotFoundError(f"Run dir not found: {run_dir}")

        # Load config
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        cfg = load_yaml(cfg_path)

        # Device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        # Build model + load checkpoint
        model = build_model(cfg)
        ckpt_path = run_dir / "checkpoints" / checkpoint_name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

        # Build transform
        image_size = cfg["model"]["image_size"]
        transform = get_base_transform(image_size)

        return cls(model, transform, device=device)

    # ═══════════════════════════════════════════════════════════
    # Predict — single image
    # ═══════════════════════════════════════════════════════════
    @torch.no_grad()
    def predict(self, image: str | Path | Image.Image | np.ndarray) -> dict:
        """
        Predict on one image.

        Args:
            image: file path, PIL Image, or numpy array

        Returns:
            dict:
                {
                    "predicted_class": 0,
                    "predicted_label": "fractured",
                    "confidence": 0.8734,
                    "probabilities": [0.8734, 0.1266],
                }
        """
        # 1. Load image as RGB PIL
        img = self._load_image(image)

        # 2. Preprocess + add batch dim + move to device
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        # 3. Forward pass
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy().tolist()

        # 4. Pick predicted class
        pred_idx = int(np.argmax(probs))
        return {
            "predicted_class": pred_idx,
            "predicted_label": CLASS_NAMES.get(pred_idx, str(pred_idx)),
            "confidence": float(probs[pred_idx]),
            "probabilities": probs,
        }

    # ═══════════════════════════════════════════════════════════
    # Predict — batch
    # ═══════════════════════════════════════════════════════════
    @torch.no_grad()
    def predict_batch(
        self,
        images: list[str | Path | Image.Image | np.ndarray],
        batch_size: int = 16,
    ) -> list[dict]:
        """
        Predict on a list of images.

        Returns a list of dicts (same format as predict()).
        """
        results = []
        for i in range(0, len(images), batch_size):
            chunk = images[i:i + batch_size]
            tensors = torch.stack([
                self.transform(self._load_image(img)) for img in chunk
            ]).to(self.device)

            logits = self.model(tensors)
            probs_batch = torch.softmax(logits, dim=1).cpu().numpy()

            for probs in probs_batch:
                probs_list = probs.tolist()
                pred_idx = int(np.argmax(probs_list))
                results.append({
                    "predicted_class": pred_idx,
                    "predicted_label": CLASS_NAMES.get(pred_idx, str(pred_idx)),
                    "confidence": float(probs_list[pred_idx]),
                    "probabilities": probs_list,
                })

        return results


    # ═══════════════════════════════════════════════════════════
    # Predict — folder
    # ═══════════════════════════════════════════════════════════
    @torch.no_grad()
    def predict_folder(
        self,
        folder: str | Path,
        batch_size: int = 16,
    ) -> dict:
        """
        Predict on all images in a folder.

        Returns:
            {
                "folder": str,
                "num_images": N,
                "results": [
                    {"filename": "img_001.png", ...same as predict()...},
                    ...
                ],
            }
        """
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder}")

        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in extensions
        )

        if not image_paths:
            raise FileNotFoundError(f"No images found in {folder}")

        # Batch predict
        results = self.predict_batch(image_paths, batch_size=batch_size)
        # Attach filenames
        for path, res in zip(image_paths, results):
            res["filename"] = path.name

        return {
            "folder": str(folder),
            "num_images": len(results),
            "results": results,
        }
    

    # ═══════════════════════════════════════════════════════════
    # Internal — convert input to PIL Image
    # ═══════════════════════════════════════════════════════════
    @staticmethod
    def _load_image(image) -> Image.Image:
        """Convert path / PIL / numpy → RGB PIL Image."""
        if isinstance(image, (str, Path)):
            img = Image.open(image)
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            img = image
        else:
            raise TypeError(
                f"Unsupported image type: {type(image)}. "
                f"Expected: str, Path, PIL.Image, or np.ndarray."
            )

        # Force RGB (3 channels)
        return img.convert("RGB")

