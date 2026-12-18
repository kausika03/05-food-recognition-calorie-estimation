import streamlit as st
from PIL import Image
from src.model import predict_food_and_calories

st.set_page_config(page_title="Food Recognition & Calorie Estimation", page_icon="🍕")
st.title("🍕 Food Recognition & Calorie Estimation")

uploaded = st.file_uploader("Upload a food image (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Food", width=250)
    food, kcal, conf, is_demo = predict_food_and_calories(img)
    if is_demo:
        st.info("Demo Mode: No PyTorch weights (`artifacts/food_cnn.pt`) found — showing deterministic demo prediction.")
    col1, col2 = st.columns(2)
    col1.metric("Predicted Food", food.replace("_", " ").title())
    col2.metric("Estimated Calories", f"{kcal} kcal / serving")
    st.caption(f"Confidence: {conf*100:.1f}%")
