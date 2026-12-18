# 05 · Food Recognition & Calorie Estimation

## Problem
Identify food items from images and estimate their caloric content (`kcal` per serving).

## Dataset / Inputs
- **Original:** Food item image dataset (`128x128` RGB) + calorie lookup table.
- **Demo Mode:** Deterministic fallback in `src/model.py` when `artifacts/food_cnn.pt` is not present.

## Architecture
```mermaid
flowchart LR
    A["Food Image (128x128 RGB)"] --> B["Normalize [0,1]"]
    B --> C["PyTorch CNN (or Demo Fallback)"]
    C --> D["Food Class"]
    D --> E["Calorie Lookup (kcal)"]
```

## Tech Stack
`torch`, `torchvision`, `Pillow`, `numpy`, `streamlit`

## Metrics / Evaluation
- **Weights:** Not bundled in repo due to size; app runs in **Demo Mode** unless `artifacts/food_cnn.pt` is provided.

## Limitations
- Calorie estimation is a static per-serving lookup and does not estimate portion size/weight from depth.

## Local Run
```bash
streamlit run app.py
```
