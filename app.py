import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

st.set_page_config(page_title="Crop Disease Detection", layout="centered")

st.title("🌿 Crop Disease Detection")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5")

model = load_model()



if os.path.exists("class_names.json"):
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
else:
    
    st.warning("class_names.json not found. Using default names.")
    class_names = [f"Class {i}" for i in range(model.output_shape[-1])]


uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(prediction))

    
    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence * 100:.2f}%")

    
    if "blight" in predicted_class.lower():
        st.write("💊 Remedy: Remove infected leaves, use fungicide sprays.")
    elif "mold" in predicted_class.lower():
        st.write("💊 Remedy: Reduce humidity, ensure proper air circulation.")
    elif "healthy" in predicted_class.lower():
        st.write("✅ Plant looks healthy!")