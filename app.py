import os
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

st.set_page_config(page_title="EuroSAT Land Cover Classification", page_icon="🛰️", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "eurosat_cnn_model.keras")
PREPROCESS_PATH = os.path.join(BASE_DIR, "eurosat_preprocessing (1).pkl")


@st.cache_resource
def load_model_and_preprocessing():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(PREPROCESS_PATH):
        raise FileNotFoundError(f"Preprocessing file not found: {PREPROCESS_PATH}")

    trained_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    preprocessing = joblib.load(PREPROCESS_PATH)

    if not {"classes", "mean"}.issubset(preprocessing):
        raise ValueError("Preprocessing file must contain 'classes' and 'mean'.")

    class_names = np.asarray(preprocessing["classes"])
    image_size = tuple(int(v) for v in preprocessing.get("image_size", (64, 64)))

    inference_datagen = ImageDataGenerator(
        rescale=preprocessing.get("rescale", 1.0 / 255),
        samplewise_center=preprocessing.get("samplewise_center", True),
        featurewise_center=preprocessing.get("featurewise_center", True)
    )
    inference_datagen.mean = preprocessing["mean"]
    return trained_model, class_names, image_size, inference_datagen


def preprocess_uploaded_image(image, image_size, inference_datagen):
    image = image.convert("RGB")
    image = image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
    image_array = np.asarray(image, dtype=np.float32)
    image_array = inference_datagen.standardize(image_array)
    return np.expand_dims(image_array, axis=0)
st.markdown("""
<style>
.prediction-card {
    background: linear-gradient(135deg, #173b63, #245b83);
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #3979a8;
    margin-bottom: 18px;
}
.prediction-label { color: #d9eafa; font-size: 15px; margin-bottom: 7px; }
.prediction-class { color: white; font-size: 30px; font-weight: 750; margin: 0 0 12px 0; }
.prediction-confidence { color: #b8f2d0; font-size: 27px; font-weight: 750; margin: 0; }
.score-heading { font-size: 20px; font-weight: 700; margin: 8px 0 14px 0; }
</style>
""", unsafe_allow_html=True)

st.title("🛰️ EuroSAT Land Cover Classification")
st.write("Upload a satellite image to predict its land-cover category using a CNN trained on the EuroSAT RGB dataset.")
st.info("Supported formats: JPG, JPEG and PNG. For best results, use a satellite or aerial image similar to EuroSAT.")

try:
    model, class_names, image_size, datagen = load_model_and_preprocessing()
except Exception as error:
    st.error(f"Unable to load the trained model or preprocessing file: {error}")
    st.stop()

uploaded_file = st.file_uploader("Choose a satellite image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        uploaded_image = Image.open(uploaded_file).convert("RGB")
        input_array = preprocess_uploaded_image(uploaded_image, image_size, datagen)

        with st.spinner("Analysing satellite image..."):
            probabilities = model.predict(input_array, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        if predicted_index >= len(class_names):
            st.error("Model output count does not match the saved class names. Check that both files are from the same training run.")
            st.stop()

        predicted_class = str(class_names[predicted_index])
        confidence = float(probabilities[predicted_index]) * 100

        image_column, result_column = st.columns([1, 1])
        with image_column:
            st.subheader("Uploaded image")
            st.image(
                uploaded_image,
                caption="Uploaded satellite image",
                use_container_width=True
            )
        with result_column:
            st.subheader("Prediction")

            st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-label">Predicted land-cover class</div>
                <div class="prediction-class">🌍 {predicted_class}</div>
                <div class="prediction-label">Model confidence</div>
                <p class="prediction-confidence">{confidence:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="score-heading">Class-wise prediction scores</div>', unsafe_allow_html=True)

            score_table = sorted(zip(class_names.astype(str), probabilities.astype(float)), key=lambda item: item[1], reverse=True)
            for class_name, score in score_table:
                if class_name == predicted_class:
                    st.markdown(f"**⭐ {class_name} — {score * 100:.2f}%**")
                else:
                    st.write(f"{class_name} — {score * 100:.2f}%")
                st.progress(float(np.clip(score, 0, 1)))

            st.caption("Softmax scores indicate the model's confidence, not a guarantee that the prediction is correct.")

    except Exception as error:
        st.error(f"Could not process this image: {error}")
st.divider()
st.caption("EuroSAT RGB • CNN Image Classification Project")
