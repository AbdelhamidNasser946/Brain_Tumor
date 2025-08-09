import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Brain Tumor App", page_icon="🧠", layout="centered")
st.markdown(
    """
    <style>
    .reportview-container {background-color: #f9f9f9;}
    .sidebar .sidebar-content {background-color: #f0f2f6;}
    .stButton>button {
        border-radius: 8px;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------- SIDEBAR --------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4149/4149678.png", width=80)
st.sidebar.title("🧠 Brain Tumor App")

# Default to About page
if "page" not in st.session_state:
    st.session_state.page = "ℹ️ About / How It Works"

page = st.sidebar.radio(
    "Choose a page:",
    ["ℹ️ About / How It Works", "🔍 Detection", "🩻 Segmentation"],
    index=["ℹ️ About / How It Works", "🔍 Detection", "🩻 Segmentation"].index(st.session_state.page)
)

# -------------------- ABOUT PAGE --------------------
if page == "ℹ️ About / How It Works":
    st.header("ℹ️ About This App")
    st.write("""
    This application is designed to assist in **brain tumor detection** and **segmentation** from MRI scans.
    It uses **deep learning models** trained on medical image datasets to:
    - **Detect** if a tumor is present.
    - **Segment** the tumor area for further analysis.

    ### How It Works:
    1. **Upload an MRI image** of the brain.
    2. **Detection model** predicts if a tumor exists.
    3. **Segmentation model** outlines the tumor region.

    ⚠️ *Disclaimer:* This tool is for educational and research purposes only and should not be used for medical diagnosis.
    """)

    st.subheader("🖼 Example MRI Scans")
    col1, col2, col3 = st.columns(3)
    col1.image(r"D:\Test_data\Brain\24 no.jpg", caption="Normal Brain MRI", use_container_width=True)
    col2.image(r"D:\Test_data\Brain\Y103.jpg", caption="Tumor Present", use_container_width=True)
    col3.image(r"D:\Test_data\Brain\TCGA_CS_4944_20010208_20.jpg", caption="Segmentation ", use_container_width=True)



# -------------------- DETECTION PAGE --------------------
elif page == "🔍 Detection":
    st.header("Brain Tumor Detection")
    st.write("Upload an MRI image to check if a tumor is detected.")


    @st.cache_resource
    def load_detection_model():
        model_path = r"D:\programming\Course\Training_Projects\Ai\Brain_Tumor\Detection\brain_tumor_detect(1).h5"
        if not os.path.exists(model_path):
            st.error(f"Model file '{model_path}' not found.")
            return None
        try:
            return tf.keras.models.load_model(model_path)
        except Exception as e:
            st.error(f"Error loading detection model: {e}")
            return None


    detection_model = load_detection_model()
    class_indices = {'No': 0, 'Yes': 1}
    idx_to_label = {v: k for k, v in class_indices.items()}


    def preprocess_detection_image(image):
        img = load_img(image, target_size=(224, 224))
        img_array = img_to_array(img) / 255.0
        return np.expand_dims(img_array, axis=0)


    uploaded_file = st.file_uploader("📤 Upload a brain MRI image...", type=["jpg", "jpeg", "png"])
    if uploaded_file and detection_model:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded MRI", use_container_width=True)
        with st.spinner("Analyzing..."):
            processed_img = preprocess_detection_image(uploaded_file)
            pred = detection_model.predict(processed_img)
            predicted_class_index = np.argmax(pred, axis=1)[0]
            predicted_label = idx_to_label[predicted_class_index]
            confidence = np.max(pred)

        st.success(f"Prediction: **{predicted_label}**")
        st.info(f"Confidence: **{confidence * 100:.2f}%**")

        st.subheader("Class Probabilities:")
        for idx, prob in enumerate(pred[0]):
            st.progress(float(prob))
            st.write(f"{idx_to_label[idx]}: {prob * 100:.2f}%")

# -------------------- SEGMENTATION PAGE --------------------
elif page == "🩻 Segmentation":
    st.header("Brain Tumor Segmentation")
    st.write("Upload an MRI image to generate a tumor segmentation mask.")


    @st.cache_resource
    def load_segmentation_model():
        model_path = r"D:\programming\Course\Training_Projects\Ai\Brain_Tumor\Segmentation\segm_unet.h5"
        if not os.path.exists(model_path):
            st.error(f"Segmentation model file '{model_path}' not found.")
            return None
        try:
            return tf.keras.models.load_model(model_path, compile=False)
        except Exception as e:
            st.error(f"Error loading segmentation model: {e}")
            return None


    segmentation_model = load_segmentation_model()


    def preprocess_segmentation_image(image):
        image = image.resize((256, 256))
        img_array = np.array(image) / 255.0
        return np.expand_dims(img_array, axis=0)


    uploaded_file = st.file_uploader("📤 Upload a brain MRI image...", type=["jpg", "jpeg", "png"])
    if uploaded_file and segmentation_model:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI", use_container_width=True)
        with st.spinner("Segmenting..."):
            processed_img = preprocess_segmentation_image(image)
            pred_mask = segmentation_model.predict(processed_img)[0]
            pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
            pred_mask_img = Image.fromarray(pred_mask.squeeze())

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original MRI", use_container_width=True)
        with col2:
            st.image(pred_mask_img, caption="Predicted Tumor Mask", use_container_width=True)
