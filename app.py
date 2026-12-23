import streamlit as st
import numpy as np
import joblib
import onnxruntime as ort
from PIL import Image


# -------------------- PAGE CONFIGURATION --------------------
st.set_page_config(
    page_title="Explore Photo AI",
    page_icon="🔬",
    layout="centered"
)

MODEL_PATH = "models/xgboost_defect_model.pkl"
ONNX_PATH = "models/mobilenetv2_feature_extractor.onnx"


# -------------------- SIMPLE STYLE --------------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #f1f5f9;
}
.block-container {
    max-width: 950px;
    padding-top: 3.5rem;
    padding-bottom: 2rem;
}
h1, h2, h3, p, label {
    color: #f1f5f9;
}
.app-heading {
    text-align: center;
    color: #38bdf8;
    font-size: 34px;
    font-weight: 800;
    line-height: 1.35;
    margin: 0 0 8px 0;
    padding: 8px 0;
    overflow: visible;
}
.app-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 28px;
}
.credit-card {
    margin-top: 55px;
    padding: 35px 20px;
    border-radius: 22px;
    text-align: center;
    background: #111c2e;
    border: 1px solid rgba(255,255,255,0.14);
}
.credit-name {
    font-size: 30px;
    font-weight: 900;
    color: white;
    margin: 12px 0;
}
.credit-role {
    font-size: 18px;
    font-weight: 600;
    color: #E2E8F0;
}
.credit-tag {
    margin-top: 18px;
    font-size: 15px;
    color: #38BDF8;
}
div.stButton > button, div.stDownloadButton > button {
    width: 100%;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


# -------------------- LOAD AI MODELS --------------------
@st.cache_resource
def load_models():
    classifier = joblib.load(MODEL_PATH)
    vision_session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )
    input_name = vision_session.get_inputs()[0].name
    return classifier, vision_session, input_name


# -------------------- EXTRACT IMAGE FEATURES --------------------
def extract_features(image, vision_session, input_name):
    image = image.convert("RGB").resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = (image_array / 127.5) - 1.0
    image_array = np.expand_dims(image_array, axis=0)

    features = vision_session.run(
        None,
        {input_name: image_array}
    )[0]

    return features.reshape(features.shape[0], -1)


# -------------------- APP HEADER --------------------
st.markdown(
    '<div class="app-heading">🔬 EXPLORE PHOTO AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="app-subtitle">AI Industrial Defect Detection System</div>',
    unsafe_allow_html=True
)

st.write("Upload a product image to inspect its quality.")

uploaded_file = st.file_uploader(
    "Choose product image",
    type=["jpg", "jpeg", "png"]
)

# -------------------- IMAGE PREVIEW AND INSPECTION --------------------
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Product Image",
            use_container_width=True
        )

        info1, info2, info3 = st.columns(3)
        info1.metric("Width", f"{image.width} px")
        info2.metric("Height", f"{image.height} px")
        info3.metric("Color Mode", "RGB")

        if st.button("🔍 START AI INSPECTION", use_container_width=True):
            try:
                with st.spinner("Analyzing product image..."):
                    classifier, vision_session, input_name = load_models()
                    features = extract_features(
                        image,
                        vision_session,
                        input_name
                    )

                    prediction = int(classifier.predict(features)[0])
                    probabilities = classifier.predict_proba(features)[0]
                    confidence = float(probabilities[prediction]) * 100

                st.subheader("Inspection Result")

                if prediction == 1:
                    result = "GOOD"
                    st.success("✅ PRODUCT PASSED — No significant defect detected.")
                else:
                    result = "DEFECTIVE"
                    st.error("⚠️ DEFECT DETECTED — Product needs quality review.")

                st.metric("Prediction", result)
                st.metric("Confidence", f"{confidence:.2f}%")

                st.subheader("Prediction Probabilities")
                st.write(f"Defective: {probabilities[0] * 100:.2f}%")
                st.progress(float(probabilities[0]))
                st.write(f"Good: {probabilities[1] * 100:.2f}%")
                st.progress(float(probabilities[1]))

                report = f"""EXPLORE PHOTO AI
AI QUALITY INSPECTION REPORT
--------------------------------
Image: {uploaded_file.name}
Prediction: {result}
Confidence: {confidence:.2f}%

Defective Probability: {probabilities[0] * 100:.2f}%
Good Probability: {probabilities[1] * 100:.2f}%

AI Architecture:
Image -> Preprocessing -> MobileNetV2 -> Feature Extraction -> XGBoost

Developed By:
AMR MAHMOUD
Mechatronics Engineer
"""

                st.download_button(
                    "⬇️ DOWNLOAD INSPECTION REPORT",
                    data=report,
                    file_name="AI_Inspection_Report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            except Exception as error:
                st.error("The AI inspection could not be completed.")
                with st.expander("Technical error details"):
                    st.code(str(error))

    except Exception:
        st.error("Could not open this image. Please upload a valid JPG or PNG file.")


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
