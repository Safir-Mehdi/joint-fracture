from src.inference.predictor import Predictor
from PIL import Image

predictor = Predictor.from_run_dir("experiments/run_gpu_resnet50", device="cpu")

img = Image.open("data/raw/test/0/IM (12).jpg").convert("RGB")
result = predictor.predict(img)
print("Return type:", type(result))
print("Return value:", result)
