# from src.inference.predictor import Predictor
# from PIL import Image

# predictor = Predictor.from_run_dir("experiments/run_gpu_resnet50", device="cpu")

# img = Image.open("data/raw/test/0/IM (12).jpg").convert("RGB")
# result = predictor.predict(img)
# print("Return type:", type(result))
# print("Return value:", result)


# test_leaderboard.py — temporary
from jf_dashboard.data_loader import load_metrics
from jf_dashboard.components.leaderboard import render_leaderboard

# Load test metrics
df = load_metrics("test")
print(f"Loaded {len(df)} runs")

# 1. Full leaderboard — no highlight
html1 = render_leaderboard(df, sort_by="f1", selected_model="__all__")
print(f"\n1. Full leaderboard: {len(html1.data)} chars")
print(f"   Contains table? {'<table' in html1.data}")
print(f"   Contains F1 column? {'F1' in html1.data}")

# 2. Highlight resnet50
html2 = render_leaderboard(df, sort_by="f1", selected_model="resnet50")
print(f"\n2. With highlight (resnet50):")
print(f"   Contains accent_light? { '#EFF6FF' in html2.data or 'EFF6FF' in html2.data }")
print(f"   Contains opacity 0.45? {'0.45' in html2.data}")

# 3. Sort by AUC
html3 = render_leaderboard(df, sort_by="auc")
print(f"\n3. Sorted by AUC: {len(html3.data)} chars")

# 4. Empty DataFrame
import pandas as pd
html4 = render_leaderboard(pd.DataFrame(), sort_by="f1")
print(f"\n4. Empty state: {len(html4.data)} chars")
print(f"   Contains 'No metrics available'? {'No metrics available' in html4.data}")

print("\n✅ leaderboard.py smoke test passed")