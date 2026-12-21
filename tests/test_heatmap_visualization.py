from pathlib import Path
import numpy as np
from PIL import Image
from src.inference.visualization import plot_explanation

# Synthetic image + synthetic heatmap
img = Image.new("RGB", (224, 224), color=(128, 128, 128))
heatmap = np.zeros((224, 224), dtype=np.float32)
heatmap[70:150, 70:150] = 1.0

fig = plot_explanation(
    original_img=img,
    heatmap=heatmap,
    model_name="ResNet50",
    method="Grad-CAM",
    pred_label="Fractured",
    true_label="Fractured",
    confidence=0.9123,
    save_path="results/figures/xai/smoke_test.png",
    blur_radius=2.0,
)
print("✅ Saved: results/figures/xai/smoke_test.png")
