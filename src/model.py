from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

FOOD_CALORIE_DB: Dict[str, int] = {
    "apple_pie": 296,
    "burger": 540,
    "caesar_salad": 190,
    "chocolate_cake": 371,
    "french_fries": 312,
    "fried_rice": 238,
    "ice_cream": 207,
    "omelette": 154,
    "pizza": 266,
    "sushi": 143,
}
FOOD_CLASSES = list(FOOD_CALORIE_DB.keys())


def preprocess_food_image(image: Image.Image, size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """Resize and normalize food image to [0, 1] RGB array."""
    img = image.convert("RGB").resize(size)
    return np.asarray(img, dtype=np.float32) / 255.0


def predict_food_and_calories(
    image: Image.Image,
    weights_path: Path = Path(__file__).resolve().parent.parent / "artifacts" / "food_cnn.pt",
) -> Tuple[str, int, float, bool]:
    """
    Predict food item, estimated kcal per serving, and confidence.
    Returns (food_name, kcal, confidence, is_demo_mode).
    """
    arr = preprocess_food_image(image)
    if weights_path.exists():
        try:
            import torch
            model = torch.jit.load(str(weights_path), map_location="cpu")
            model.eval()
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0].numpy()
            idx = int(np.argmax(probs))
            food = FOOD_CLASSES[idx]
            return food, FOOD_CALORIE_DB[food], float(probs[idx]), False
        except Exception:
            pass

    # Deterministic demo-mode fallback
    idx = int(arr.sum() * 100) % len(FOOD_CLASSES)
    food = FOOD_CLASSES[idx]
    conf = 0.78 + (float(arr.std()) % 0.18)
    return food, FOOD_CALORIE_DB[food], min(conf, 0.96), True
