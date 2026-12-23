import streamlit as st
import numpy as np
import joblib
import onnxruntime as ort
from PIL import Image


# -------------------- PAGE SETTINGS --------------------
st.set_page_config(
    page_title="Explore Photo AI",
    page_icon="🔬",
    layout="centered"
)

MODEL_PATH = "models/xgboost_defect_model.pkl"
ONNX_PATH = "models/mobilenetv2_feature_extractor.onnx"


# -------------------- SIMPLE DESIGN --------------------
st.markdown("""
<style>
    .stApp {
        background: #0b1220;
        color: #f1f5f9;
    }
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
    }
    .main-title {
        text-align: center;
        color: #38bdf8;
        font-size: 36px;
        font-weight: 800;
        margin-bottom: 5px;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        margin-bottom: 30px;
    }
    .credit-card {
        margin-top: 55px;
        padding: 35px 20px;
        text-align: center;
        border-radius: 20px;
        background: #111c2e;
        border: 1px solid #26364d;
    }
    .credit-name {
        color: white;
        font-size: 30px;
        font-weight: 800;
        margin: 12px 0;
    }
    .credit-role {
        color: #cbd5e1;
        font-size: 18px;
    }
    .credit-tag {
        color: #38bdf8;
        margin-top: 15px;
    }
    div.stButton > button {
        width: 100%;
        background: #0284c7;
        color: white;
        border: 0;
        border-radius: 10px;
        padding: 12px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_models():
    classifier = joblib.load(MODEL_PATH)
    session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return classifier, session, input_name

# -------------------- IMAGE PROCESSING --------------------
def extract_features(image, session, input_name):
    image = image.convert("RGB").resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32)
    image_array = (image_array / 127.5) - 1.0
    image_array = np.expand_dims(image_array, axis=0)

    features = session.run(None, {input_name: image_array})[0]
    return features.reshape(features.shape[0], -1)


# -------------------- HEADER --------------------
st.markdown(
    '<div class="main-title">🔬 EXPLORE PHOTO AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">AI Industrial Defect Detection System</div>',
    unsafe_allow_html=True
)

st.write("Upload a product image to check its quality.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# -------------------- IMAGE PREVIEW --------------------
if uploaded_file:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.image(image, caption="Uploaded Product", use_container_width=True)

        with col2:
            st.subheader("Image Information")
            st.metric("Width", f"{image.width} px")
            st.metric("Height", f"{image.height} px")
            st.metric("Color", "RGB")

        if st.button("🔍 START AI INSPECTION"):
            try:
                with st.spinner("Analyzing image..."):
                    classifier, session, input_name = load_models()
                    features = extract_features(image, session, input_name)

                    prediction = int(classifier.predict(features)[0])
                    probabilities = classifier.predict_proba(features)[0]
                    confidence = float(probabilities[prediction]) * 100

                if prediction == 1:
                    result = "GOOD"
                    st.success("✅ PRODUCT PASSED — No significant defect detected.")
                else:
                    result = "DEFECTIVE"
                    st.error("⚠️ DEFECT DETECTED — Product needs quality review.")

                st.subheader("Inspection Result")
                st.metric("Prediction", result)
                st.metric("Confidence", f"{confidence:.2f}%")

                st.subheader("Class Probabilities")
                st.write(f"Defective: {probabilities[0] * 100:.2f}%")
                st.progress(float(probabilities[0]))
                st.write(f"Good: {probabilities[1] * 100:.2f}%")
                st.progress(float(probabilities[1]))

                report = f"""EXPLORE PHOTO AI
AI QUALITY INSPECTION REPORT
----------------------------
Image: {uploaded_file.name}
Prediction: {result}
Confidence: {confidence:.2f}%

Defective Probability: {probabilities[0] * 100:.2f}%
Good Probability: {probabilities[1] * 100:.2f}%

AI Architecture:
Image -> Preprocessing -> MobileNetV2 -> 1280 Features -> XGBoost

Developed By
ENG. AMR MAHMOUD
MECHATRONICS ENGINEER
"""
                st.download_button(
                    "⬇️ Download Inspection Report",
                    data=report,
                    file_name="AI_Inspection_Report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            except Exception as error:
                st.error("AI inspection failed. Check the model files and try again.")
                with st.expander("Technical details"):
                    st.code(str(error))

    except Exception:
        st.error("Unable to open this image. Please upload a valid JPG or PNG file.")


# -------------------- PROJECT INFORMATION --------------------
st.divider()
st.subheader("About the System")
st.write(
    "Explore Photo AI uses MobileNetV2 to extract visual features "
    "and XGBoost to classify products as Good or Defective."
)

col1, col2 = st.columns(2)
with col1:
    st.info("**Feature Extractor**\n\nMobileNetV2 (ONNX)")
with col2:
    st.info("**Classification Model**\n\nXGBoost")


# -------------------- YOUR ORIGINAL FOOTER DETAILS --------------------
st.markdown("""
<div class="credit-card">
    <div style="font-size:48px;">👨‍💻</div>
    <div style="font-size:16px; color:#94A3B8; letter-spacing:3px;">
        DEVELOPED BY
    </div>
    <div style="height:3px; width:150px; margin:18px auto;
                background:linear-gradient(90deg,#38BDF8,#2563EB,#06B6D4);
                border-radius:20px;"></div>

    <div class="credit-name">AMR MAHMOUD</div>

    <div class="credit-role">⚙️ Mechatronics Engineer</div>

    <div class="credit-tag">
        🤖 Artificial Intelligence • Machine Learning • Deep Learning
    </div>
    <div class="credit-tag">
        👁️ Computer Vision • NLP • Streamlit • Python
    </div>

    <div style="color:#CBD5E1; margin-top:22px;">
        ❤️ Crafted with Passion & Innovation ❤️
        <br><br>
        © 2026 EXPLORE PHOTO AI
    </div>
</div>
""", unsafe_allow_html=True)
