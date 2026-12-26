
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


# -------------------- CUSTOM STYLE & ANIMATIONS --------------------
st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #0b1220;
    color: #f1f5f9;
}

/* Page Layout */
.block-container {
    max-width: 950px;
    padding-top: 3.5rem;
    padding-bottom: 2rem;
}

/* General Text */
h1, h2, h3, p, label {
    color: #f1f5f9;
}

/* Main Heading */
.app-heading {
    text-align: center;
    color: #0f172a;
    font-size: 34px;
    font-weight: 900;
    line-height: 1.4;
    margin: 10px 0;
    padding: 12px 20px;
    border-radius: 16px;
    background: linear-gradient(
        120deg,
        #e0f2fe,
        #bae6fd,
        #f0f9ff
    );
    box-shadow: 0 0 25px rgba(56,189,248,0.25);
}

/* Subtitle */
.app-subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 15px;
    margin-bottom: 28px;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    width: 100%;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

/* Footer Card */
.credit-card {
    margin-top: 55px;
    padding: 35px 20px;
    border-radius: 22px;
    text-align: center;

    background: linear-gradient(
        135deg,
        #111c2e,
        #172b46,
        #111c2e
    );

    background-size: 200% 200%;

    border: 1px solid rgba(56,189,248,0.5);

    box-shadow: 0 0 15px rgba(56,189,248,0.2);

    animation:
        footerGlow 4s ease-in-out infinite,
        footerBackground 8s ease infinite;
}

/* Footer Glow Animation */
@keyframes footerGlow {
    0%, 100% {
        box-shadow: 0 0 15px rgba(56,189,248,0.2);
        border-color: #38bdf8;
    }

    50% {
        box-shadow: 0 0 35px rgba(6,182,212,0.55);
        border-color: #a78bfa;
    }
}

/* Footer Background Animation */
@keyframes footerBackground {
    0% {
        background-position: 0% 50%;
    }

    50% {
        background-position: 100% 50%;
    }

    100% {
        background-position: 0% 50%;
    }
}

/* Developer Logo */
.developer-logo {
    font-size: 55px;
    display: inline-block;

    animation:
        logoFloat 2.5s ease-in-out infinite,
        logoGlow 2s ease-in-out infinite alternate;
}

/* Logo Movement */
@keyframes logoFloat {
    0%, 100% {
        transform: translateY(0) rotate(-5deg);
    }

    50% {
        transform: translateY(-12px) rotate(5deg);
    }
}

/* Logo Lighting */
@keyframes logoGlow {
    from {
        filter: drop-shadow(0 0 5px #38bdf8);
    }

    to {
        filter: drop-shadow(0 0 18px #a78bfa);
    }
}

/* Developer Name */
.credit-name {
    font-size: 30px;
    font-weight: 900;
    color: #ffffff;
    margin: 12px 0;

    text-shadow: 0 0 12px #38bdf8;

    animation: nameGlow 3s ease-in-out infinite alternate;
}

/* Name Glow */
@keyframes nameGlow {
    from {
        text-shadow: 0 0 8px #38bdf8;
    }

    to {
        text-shadow:
            0 0 20px #a78bfa,
            0 0 30px #06b6d4;
    }
}

/* Developer Role */
.credit-role {
    font-size: 18px;
    font-weight: 600;
    color: #e2e8f0;
}

/* Skills */
.credit-tag {
    margin-top: 18px;
    font-size: 15px;
    color: #38bdf8;
    text-shadow: 0 0 8px rgba(56,189,248,0.5);
}

/* Reduce Animations if User Prefers */
@media (prefers-reduced-motion: reduce) {
    .credit-card,
    .developer-logo,
    .credit-name {
        animation: none;
    }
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
    '<div class="app-subtitle">'
    'AI Industrial Defect Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.write("Upload a product image to inspect its quality.")


# -------------------- IMAGE UPLOAD --------------------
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


        # -------------------- AI INSPECTION --------------------
        if st.button(
            "🔍 START AI INSPECTION",
            use_container_width=True
        ):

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

                    # Get probability according to the model class
                    classes = list(classifier.classes_)

                    defective_index = classes.index(0)
                    good_index = classes.index(1)

                    defective_probability = float(
                        probabilities[defective_index]
                    )

                    good_probability = float(
                        probabilities[good_index]
                    )

                    confidence = float(
                        probabilities[classes.index(prediction)]
                    ) * 100


                # -------------------- DISPLAY RESULT --------------------
                st.subheader("Inspection Result")

                if prediction == 1:

                    result = "GOOD"

                    st.success(
                        "✅ PRODUCT PASSED — No significant defect detected."
                    )

                else:

                    result = "DEFECTIVE"

                    st.error(
                        "⚠️ DEFECT DETECTED — Product needs quality review."
                    )


                st.metric("Prediction", result)

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )


                # -------------------- PREDICTION PROBABILITIES --------------------
                st.subheader("Prediction Probabilities")

                st.write(
                    f"Defective: {defective_probability * 100:.2f}%"
                )

                st.progress(defective_probability)

                st.write(
                    f"Good: {good_probability * 100:.2f}%"
                )

                st.progress(good_probability)


                # -------------------- GENERATE REPORT --------------------
                report = f"""
EXPLORE PHOTO AI
AI QUALITY INSPECTION REPORT
--------------------------------

Image: {uploaded_file.name}

Prediction: {result}

Confidence: {confidence:.2f}%

Defective Probability: {defective_probability * 100:.2f}%

Good Probability: {good_probability * 100:.2f}%


AI Architecture:

Image -> Preprocessing -> MobileNetV2
-> Feature Extraction -> XGBoost


Developed By:

AMR MAHMOUD

Mechatronics Engineer
"""


                # -------------------- DOWNLOAD REPORT --------------------
                st.download_button(
                    "⬇️ DOWNLOAD INSPECTION REPORT",
                    data=report,
                    file_name="AI_Inspection_Report.txt",
                    mime="text/plain",
                    use_container_width=True
                )


            except Exception as error:

                st.error(
                    "The AI inspection could not be completed."
                )

                with st.expander("Technical error details"):

                    st.code(str(error))


    except Exception:

        st.error(
            "Could not open this image. "
            "Please upload a valid JPG or PNG file."
        )


# -------------------- ANIMATED FOOTER --------------------
st.markdown("""

<style>

@keyframes floatCard{

0%{transform:translateY(0px);}
50%{transform:translateY(-10px);}
100%{transform:translateY(0px);}

}

@keyframes glow{

0%{box-shadow:0 0 20px rgba(56,189,248,.25);}
50%{box-shadow:0 0 45px rgba(56,189,248,.75);}
100%{box-shadow:0 0 20px rgba(56,189,248,.25);}

}

@keyframes textGlow{

0%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

50%{
text-shadow:
0 0 20px white,
0 0 45px #38BDF8,
0 0 70px #2563EB;
}

100%{
text-shadow:
0 0 10px #38BDF8,
0 0 20px #2563EB;
}

}

.credit-card{

margin-top:80px;

padding:60px;

border-radius:35px;

background:rgba(255,255,255,.08);

backdrop-filter:blur(25px);

-webkit-backdrop-filter:blur(25px);

border:1px solid rgba(255,255,255,.18);

animation:
floatCard 6s ease-in-out infinite,
glow 4s infinite;

text-align:center;

overflow:hidden;

position:relative;

}

.credit-card::before{

content:"";

position:absolute;

width:350px;

height:350px;

background:#38BDF8;

opacity:.18;

filter:blur(90px);

top:-180px;

right:-120px;

border-radius:50%;

}

.credit-card::after{

content:"";

position:absolute;

width:280px;

height:280px;

background:#2563EB;

opacity:.15;

filter:blur(80px);

bottom:-140px;

left:-120px;

border-radius:50%;

}

.name{

font-size:62px;

font-weight:900;

letter-spacing:5px;

color:white;

animation:textGlow 3s infinite;

margin-bottom:10px;

}

.role{

font-size:28px;

font-weight:600;

color:#E2E8F0;

}

.tag{

margin-top:25px;

font-size:22px;

color:white;

letter-spacing:2px;

}

.line{

width:220px;

height:4px;

margin:auto;

margin-top:20px;

margin-bottom:25px;

background:linear-gradient(90deg,#38BDF8,#2563EB,#06B6D4);

border-radius:20px;

}

.footerText{

font-size:18px;

color:#CBD5E1;

margin-top:25px;

}

</style>

<div class="credit-card">

<div style="font-size:70px;">
👨‍💻
</div>

<div style="font-size:22px;color:#94A3B8;letter-spacing:3px;">
DEVELOPED BY
</div>

<div class="line"></div>

<div class="name">
AMR MAHMOUD
</div>

<div class="role">
⚙️ Mechatronics Engineer
</div>

<div class="tag">

🤖 Artificial Intelligence • Machine Learning • Deep Learning

</div>

<div class="tag">

👁️ Computer Vision • NLP • Streamlit • Python

</div>


<div class="footer-text">
        ❤️ Crafted with Passion & Innovation ❤️
        <br><br>
        © 2026 EXPLORE PHOTO AI
</div>


""", unsafe_allow_html=True)
