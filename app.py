# ============================================================
# 🚀 EXPLORE PHOTO AI
# Industrial Defect Detection System
# Part 1 / 5
# ============================================================

import streamlit as st
import streamlit.components.v1 as components

import numpy as np
import joblib
import onnxruntime as ort

from PIL import Image


# ============================================================
# HTML RENDER ENGINE
# ============================================================

_original_markdown = st.markdown


def smart_markdown(body, *args, **kwargs):

    if isinstance(body, str):

        html_tags = [
            "<div",
            "<section",
            "<style",
            "<span",
            "<h1",
            "<h2",
            "<h3",
            "<p ",
            "<footer",
            "<main",
            "<header"
        ]

        is_html = any(
            tag in body.lower()
            for tag in html_tags
        )

        if is_html:
            st.html(body)
            return

    _original_markdown(
        body,
        *args,
        **kwargs
    )


st.markdown = smart_markdown



# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Explore Photo AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# GLOBAL APP VARIABLES
# ============================================================

APP_NAME = "EXPLORE PHOTO"
APP_SUBTITLE = "AI INDUSTRIAL VISION LAB"

MODEL_NAME = "XGBoost"
VISION_ENGINE = "MobileNetV2"
FEATURE_COUNT = "1280"

MODEL_PATH = "models/xgboost_defect_model.pkl"
ONNX_PATH = "models/mobilenetv2_feature_extractor.onnx"


# ============================================================
# MAIN PREMIUM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ========================================================
       GLOBAL RESET
       ======================================================== */

    * {
        box-sizing: border-box;
    }

    html {
        scroll-behavior: smooth;
    }

    body {
        margin: 0;
        padding: 0;
        overflow-x: hidden;
    }

    /* ========================================================
       STREAMLIT CLEANUP
       ======================================================== */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    /* Keep Streamlit header for Sidebar toggle */

    header {
        visibility: visible !important;
    }

    [data-testid="stHeader"] {
    display: block !important;
    visibility: visible !important;
    background: transparent !important;
    }

    [data-testid="stToolbar"] {
    display: none;
    }

    /* ========================================================
       MAIN APP BACKGROUND
       ======================================================== */

    .stApp {

        background:
            radial-gradient(
                circle at 10% 10%,
                rgba(0, 229, 255, 0.15),
                transparent 25%
            ),

            radial-gradient(
                circle at 90% 20%,
                rgba(124, 58, 237, 0.16),
                transparent 25%
            ),

            radial-gradient(
                circle at 50% 100%,
                rgba(14, 165, 233, 0.12),
                transparent 30%
            ),

            linear-gradient(
                135deg,
                #020617 0%,
                #061126 35%,
                #071a2d 65%,
                #020617 100%
            );

        color: #f8fafc;
    }

    /* ========================================================
       MAIN CONTAINER
       ======================================================== */

    .block-container {

        max-width: 1500px;

        padding-top: 35px;
        padding-left: 45px;
        padding-right: 45px;
        padding-bottom: 80px;
    }

    /* ========================================================
       CUSTOM SCROLLBAR
       ======================================================== */

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #020617;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(
            180deg,
            #00e5ff,
            #7c3aed
        );

        border-radius: 20px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(
            180deg,
            #22d3ee,
            #a855f7
        );
    }

    /* ========================================================
       ANIMATIONS
       ======================================================== */

    @keyframes float {

        0% {
            transform: translateY(0px);
        }

        50% {
            transform: translateY(-12px);
        }

        100% {
            transform: translateY(0px);
        }
    }

    @keyframes pulse {

        0% {
            opacity: 0.45;
            transform: scale(1);
        }

        50% {
            opacity: 1;
            transform: scale(1.08);
        }

        100% {
            opacity: 0.45;
            transform: scale(1);
        }
    }

    @keyframes glow {

        0% {
            box-shadow:
                0 0 10px rgba(0, 229, 255, 0.15);
        }

        50% {
            box-shadow:
                0 0 35px rgba(0, 229, 255, 0.38);
        }

        100% {
            box-shadow:
                0 0 10px rgba(0, 229, 255, 0.15);
        }
    }

    @keyframes shine {

        0% {
            transform: translateX(-120%);
        }

        100% {
            transform: translateX(120%);
        }
    }

    @keyframes wave {

        0% {
            transform: translateX(-10%);
        }

        50% {
            transform: translateX(10%);
        }

        100% {
            transform: translateX(-10%);
        }
    }

    @keyframes rotate {

        from {
            transform: rotate(0deg);
        }

        to {
            transform: rotate(360deg);
        }
    }

    @keyframes appear {

        0% {
            opacity: 0;
            transform: translateY(20px);
        }

        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes neon {

        0% {
            text-shadow:
                0 0 5px rgba(34, 211, 238, 0.3);
        }

        50% {
            text-shadow:
                0 0 25px rgba(34, 211, 238, 0.8),
                0 0 45px rgba(124, 58, 237, 0.4);
        }

        100% {
            text-shadow:
                0 0 5px rgba(34, 211, 238, 0.3);
        }
    }

    /* ========================================================
       FLOATING ORBS
       ======================================================== */

    .orb {

        position: fixed;

        border-radius: 50%;

        pointer-events: none;

        z-index: 0;

        filter: blur(2px);

        opacity: 0.35;
    }

    .orb-one {

        width: 180px;
        height: 180px;

        top: 8%;
        left: -70px;

        background:
            radial-gradient(
                circle,
                rgba(0, 229, 255, 0.45),
                transparent 70%
            );

        animation:
            float 8s ease-in-out infinite;
    }

    .orb-two {

        width: 230px;
        height: 230px;

        right: -100px;
        top: 35%;

        background:
            radial-gradient(
                circle,
                rgba(124, 58, 237, 0.42),
                transparent 70%
            );

        animation:
            float 10s ease-in-out infinite reverse;
    }

    .orb-three {

        width: 160px;
        height: 160px;

        bottom: 5%;
        left: 35%;

        background:
            radial-gradient(
                circle,
                rgba(14, 165, 233, 0.35),
                transparent 70%
            );

        animation:
            pulse 7s ease-in-out infinite;
    }

    /* ========================================================
       HERO SECTION
       ======================================================== */

    .hero {

        position: relative;

        min-height: 390px;

        padding: 60px 50px;

        border-radius: 35px;

        overflow: hidden;

        border: 1px solid
            rgba(148, 163, 184, 0.16);

        background:

            linear-gradient(
                135deg,
                rgba(15, 23, 42, 0.82),
                rgba(8, 47, 73, 0.55)
            );

        backdrop-filter: blur(25px);

        -webkit-backdrop-filter: blur(25px);

        box-shadow:

            0 25px 80px
            rgba(0, 0, 0, 0.38),

            inset 0 1px 0
            rgba(255, 255, 255, 0.08);

        animation:
            appear 0.9s ease-out;
    }

    .hero::before {

        content: "";

        position: absolute;

        width: 600px;
        height: 600px;

        right: -250px;
        top: -350px;

        border-radius: 50%;

        background:
            radial-gradient(
                circle,
                rgba(0, 229, 255, 0.20),
                transparent 65%
            );

        animation:
            pulse 6s ease-in-out infinite;
    }

    .hero::after {

        content: "";

        position: absolute;

        left: -20%;
        bottom: -85px;

        width: 140%;

        height: 150px;

        border-radius: 50%;

        background:
            linear-gradient(
                90deg,
                transparent,
                rgba(0, 229, 255, 0.07),
                rgba(124, 58, 237, 0.08),
                transparent
            );

        animation:
            wave 9s ease-in-out infinite;
    }

    /* ========================================================
       HERO BADGE
       ======================================================== */

    .hero-badge {

        display: inline-flex;

        align-items: center;

        gap: 10px;

        padding: 9px 18px;

        border-radius: 100px;

        background:
            rgba(14, 165, 233, 0.09);

        border:
            1px solid
            rgba(34, 211, 238, 0.25);

        color: #67e8f9;

        font-size: 13px;

        font-weight: 700;

        letter-spacing: 2px;

        text-transform: uppercase;

        margin-bottom: 22px;

        box-shadow:
            0 0 25px
            rgba(34, 211, 238, 0.08);
    }

    .hero-badge-dot {

        width: 8px;
        height: 8px;

        border-radius: 50%;

        background: #22d3ee;

        box-shadow:
            0 0 12px
            rgba(34, 211, 238, 0.9);

        animation:
            pulse 1.8s infinite;
    }

    /* ========================================================
       HERO TITLE
       ======================================================== */

    .hero-title {

        position: relative;

        z-index: 2;

        margin: 0;

        font-size: clamp(
            42px,
            6vw,
            82px
        );

        line-height: 0.95;

        font-weight: 900;

        letter-spacing: -4px;

        color: #f8fafc;

        animation:
            neon 4s ease-in-out infinite;
    }

    .hero-title-gradient {

        background:
            linear-gradient(
                90deg,
                #ffffff 0%,
                #67e8f9 35%,
                #22d3ee 65%,
                #a78bfa 100%
            );

        -webkit-background-clip: text;

        -webkit-text-fill-color: transparent;

        background-clip: text;
    }

    /* ========================================================
       HERO DESCRIPTION
       ======================================================== */

    .hero-description {

        position: relative;

        z-index: 2;

        max-width: 720px;

        margin-top: 25px;

        font-size: 17px;

        line-height: 1.8;

        color: #94a3b8;

        font-weight: 400;
    }

    .hero-description strong {

        color: #e2e8f0;

        font-weight: 700;
    }

    /* ========================================================
       HERO MINI STATS
       ======================================================== */

    .hero-stats {

        position: relative;

        z-index: 3;

        display: flex;

        flex-wrap: wrap;

        gap: 14px;

        margin-top: 35px;
    }

    .hero-stat {

        padding: 12px 18px;

        border-radius: 14px;

        border:
            1px solid
            rgba(148, 163, 184, 0.14);

        background:
            rgba(15, 23, 42, 0.45);

        backdrop-filter: blur(12px);

        color: #cbd5e1;

        font-size: 13px;

        font-weight: 600;

        transition:
            all 0.3s ease;
    }

    .hero-stat:hover {

        transform:
            translateY(-4px);

        border-color:
            rgba(34, 211, 238, 0.4);

        box-shadow:
            0 10px 30px
            rgba(34, 211, 238, 0.08);
    }

    .hero-stat span {

        color: #22d3ee;

        font-weight: 800;
    }

    /* ========================================================
       HERO VISUAL CORE
       ======================================================== */

    .hero-core {

        position: absolute;

        right: 55px;
        top: 50%;

        width: 230px;
        height: 230px;

        transform:
            translateY(-50%);

        border-radius: 50%;

        border:
            1px solid
            rgba(34, 211, 238, 0.25);

        background:
            radial-gradient(
                circle,
                rgba(34, 211, 238, 0.08),
                rgba(124, 58, 237, 0.05),
                transparent 68%
            );

        box-shadow:
            0 0 80px
            rgba(34, 211, 238, 0.10);

        animation:
            float 7s ease-in-out infinite;
    }

    .hero-core::before {

        content: "";

        position: absolute;

        inset: 22px;

        border-radius: 50%;

        border:
            1px dashed
            rgba(34, 211, 238, 0.35);

        animation:
            rotate 18s linear infinite;
    }

    .hero-core::after {

        content: "AI";

        position: absolute;

        inset: 0;

        display: flex;

        align-items: center;

        justify-content: center;

        font-size: 62px;

        font-weight: 900;

        color: #67e8f9;

        text-shadow:
            0 0 25px
            rgba(34, 211, 238, 0.7);
    }

    /* ========================================================
       SECTION HEADER
       ======================================================== */

    .section-header {

        margin-top: 42px;

        margin-bottom: 22px;

        display: flex;

        align-items: center;

        justify-content: space-between;
    }

    .section-title {

        font-size: 22px;

        font-weight: 800;

        color: #f1f5f9;

        letter-spacing: -0.5px;
    }

    .section-subtitle {

        color: #64748b;

        font-size: 13px;

        margin-top: 5px;
    }

    /* ========================================================
       FEATURE CARDS
       ======================================================== */

    .feature-card {

        position: relative;

        min-height: 180px;

        padding: 25px;

        border-radius: 24px;

        overflow: hidden;

        background:
            linear-gradient(
                145deg,
                rgba(15, 23, 42, 0.72),
                rgba(8, 47, 73, 0.35)
            );

        border:
            1px solid
            rgba(148, 163, 184, 0.12);

        backdrop-filter: blur(18px);

        box-shadow:
            0 20px 50px
            rgba(0, 0, 0, 0.18);

        transition:
            transform 0.35s ease,
            border-color 0.35s ease,
            box-shadow 0.35s ease;

        animation:
            appear 0.7s ease-out;
    }

    .feature-card:hover {

        transform:
            translateY(-8px);

        border-color:
            rgba(34, 211, 238, 0.30);

        box-shadow:
            0 25px 60px
            rgba(0, 229, 255, 0.08);
    }

    .feature-card::before {

        content: "";

        position: absolute;

        top: 0;
        left: 0;

        width: 100%;
        height: 2px;

        background:
            linear-gradient(
                90deg,
                transparent,
                #22d3ee,
                #8b5cf6,
                transparent
            );

        opacity: 0.7;
    }

    .feature-icon {

        width: 54px;
        height: 54px;

        display: flex;

        align-items: center;
        justify-content: center;

        border-radius: 16px;

        font-size: 25px;

        background:
            rgba(34, 211, 238, 0.08);

        border:
            1px solid
            rgba(34, 211, 238, 0.16);

        box-shadow:
            inset 0 0 25px
            rgba(34, 211, 238, 0.04);

        margin-bottom: 18px;

        animation:
            float 5s ease-in-out infinite;
    }

    .feature-title {

        color: #e2e8f0;

        font-size: 17px;

        font-weight: 800;

        margin-bottom: 8px;
    }

    .feature-text {

        color: #64748b;

        font-size: 13px;

        line-height: 1.7;
    }

    /* ========================================================
       SIDEBAR
       ======================================================== */

    [data-testid="stSidebar"] {

        background:
            linear-gradient(
                180deg,
                rgba(2, 6, 23, 0.98),
                rgba(3, 15, 30, 0.98)
            );

        border-right:
            1px solid
            rgba(34, 211, 238, 0.10);
    }

    [data-testid="stSidebar"] > div {

        padding-top: 25px;
    }

    .sidebar-brand {

        text-align: center;

        padding: 15px 10px 30px;
    }

    .sidebar-logo {

        width: 70px;
        height: 70px;

        margin: 0 auto 15px;

        display: flex;

        align-items: center;
        justify-content: center;

        border-radius: 22px;

        background:
            linear-gradient(
                135deg,
                rgba(34, 211, 238, 0.16),
                rgba(124, 58, 237, 0.18)
            );

        border:
            1px solid
            rgba(34, 211, 238, 0.25);

        font-size: 32px;

        box-shadow:
            0 0 35px
            rgba(34, 211, 238, 0.12);

        animation:
            glow 4s ease-in-out infinite;
    }

    .sidebar-name {

        font-size: 20px;

        font-weight: 900;

        letter-spacing: 2px;

        color: #f8fafc;
    }

    .sidebar-tagline {

        font-size: 11px;

        color: #64748b;

        letter-spacing: 1.5px;

        margin-top: 5px;
    }

    .sidebar-divider {

        height: 1px;

        width: 100%;

        margin: 10px 0 25px;

        background:
            linear-gradient(
                90deg,
                transparent,
                rgba(34, 211, 238, 0.25),
                transparent
            );
    }

    .sidebar-status {

        padding: 15px;

        border-radius: 18px;

        background:
            rgba(15, 23, 42, 0.65);

        border:
            1px solid
            rgba(148, 163, 184, 0.10);

        margin-bottom: 20px;
    }

    .status-row {

        display: flex;

        align-items: center;

        justify-content: space-between;

        font-size: 12px;

        color: #94a3b8;

        margin-bottom: 10px;
    }

    .status-row:last-child {

        margin-bottom: 0;
    }

    .status-online {

        display: inline-flex;

        align-items: center;

        gap: 6px;

        color: #34d399;

        font-weight: 700;
    }

    .status-dot {

        width: 7px;
        height: 7px;

        border-radius: 50%;

        background: #34d399;

        box-shadow:
            0 0 12px
            rgba(52, 211, 153, 0.8);

        animation:
            pulse 2s infinite;
    }

    /* ========================================================
       STREAMLIT BUTTONS
       ======================================================== */

    .stButton > button {

        width: 100%;

        min-height: 48px;

        border-radius: 15px;

        border:
            1px solid
            rgba(34, 211, 238, 0.18);

        background:
            linear-gradient(
                135deg,
                rgba(34, 211, 238, 0.10),
                rgba(124, 58, 237, 0.10)
            );

        color: #e2e8f0;

        font-weight: 700;

        transition:
            all 0.3s ease;
    }

    .stButton > button:hover {

        transform:
            translateY(-2px);

        border-color:
            rgba(34, 211, 238, 0.45);

        background:
            linear-gradient(
                135deg,
                rgba(34, 211, 238, 0.18),
                rgba(124, 58, 237, 0.18)
            );

        box-shadow:
            0 12px 30px
            rgba(34, 211, 238, 0.10);
    }

    /* ========================================================
       METRIC CARDS
       ======================================================== */

    [data-testid="stMetric"] {

        padding: 20px;

        border-radius: 20px;

        background:
            rgba(15, 23, 42, 0.62);

        border:
            1px solid
            rgba(148, 163, 184, 0.10);

        backdrop-filter: blur(15px);

        transition:
            transform 0.3s ease;
    }

    [data-testid="stMetric"]:hover {

        transform:
            translateY(-5px);

        border-color:
            rgba(34, 211, 238, 0.25);
    }

    [data-testid="stMetricLabel"] {

        color: #64748b !important;
    }

    [data-testid="stMetricValue"] {

        color: #67e8f9 !important;

        font-weight: 900;
    }

    /* ========================================================
       MOBILE RESPONSIVE
       ======================================================== */

    @media (max-width: 900px) {

        .block-container {

            padding-left: 20px;
            padding-right: 20px;
        }

        .hero {

            padding: 40px 28px;

            min-height: 500px;
        }

        .hero-core {

            position: relative;

            right: auto;
            top: auto;

            margin: 40px auto 0;

            transform: none;
        }

        .hero-title {

            font-size: 48px;

            letter-spacing: -2px;
        }

    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FLOATING BACKGROUND ELEMENTS
# ============================================================

st.markdown(
    """
    <div class="orb orb-one"></div>
    <div class="orb orb-two"></div>
    <div class="orb orb-three"></div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR BRAND
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">

            <div class="sidebar-logo">
                🔬
            </div>

            <div class="sidebar-name">
                EXPLORE PHOTO
            </div>

            <div class="sidebar-tagline">
                INDUSTRIAL AI VISION
            </div>

        </div>

        <div class="sidebar-divider"></div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # System Status
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="sidebar-status">

            <div class="status-row">

                <span>AI Engine</span>

                <span class="status-online">
                    <span class="status-dot"></span>
                    ONLINE
                </span>

            </div>

            <div class="status-row">

                <span>Vision Core</span>

                <span style="color:#67e8f9;">
                    READY
                </span>

            </div>

            <div class="status-row">

                <span>Inspection Mode</span>

                <span style="color:#a78bfa;">
                    ACTIVE
                </span>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # Sidebar Navigation
    # --------------------------------------------------------

    st.markdown(
        """
        <div style="
            color:#64748b;
            font-size:11px;
            font-weight:800;
            letter-spacing:2px;
            margin:20px 0 12px;
        ">
            NAVIGATION
        </div>
        """,
        unsafe_allow_html=True
    )

    st.button(
        "⌂   AI Inspection",
        use_container_width=True
    )

    st.button(
        "◉   Vision Engine",
        use_container_width=True
    )

    st.button(
        "◈   Model Intelligence",
        use_container_width=True
    )

    st.button(
        "▣   Analysis Center",
        use_container_width=True
    )

    st.button(
        "◌   System Monitor",
        use_container_width=True
    )

    # --------------------------------------------------------
    # Sidebar Model Information
    # --------------------------------------------------------

    st.markdown(
        """
        <div style="
            margin-top:30px;
            color:#64748b;
            font-size:11px;
            font-weight:800;
            letter-spacing:2px;
        ">
            AI STACK
        </div>

        <div style="
            margin-top:12px;
            padding:18px;
            border-radius:18px;
            background:rgba(15,23,42,0.55);
            border:1px solid rgba(148,163,184,0.08);
        ">

            <div style="
                color:#cbd5e1;
                font-size:12px;
                margin-bottom:12px;
            ">
                🧠 Deep Learning
            </div>

            <div style="
                color:#67e8f9;
                font-size:15px;
                font-weight:800;
                margin-bottom:16px;
            ">
                MobileNetV2
            </div>

            <div style="
                color:#cbd5e1;
                font-size:12px;
                margin-bottom:12px;
            ">
                ⚡ Machine Learning
            </div>

            <div style="
                color:#a78bfa;
                font-size:15px;
                font-weight:800;
                margin-bottom:16px;
            ">
                XGBoost
            </div>

            <div style="
                color:#cbd5e1;
                font-size:12px;
                margin-bottom:12px;
            ">
                ◈ Feature Space
            </div>

            <div style="
                color:#34d399;
                font-size:15px;
                font-weight:800;
            ">
                1280 Features
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    """
    <section class="hero">

        <div class="hero-badge">

            <span class="hero-badge-dot"></span>

            AI QUALITY INSPECTION SYSTEM

        </div>

        <h1 class="hero-title">

            <span class="hero-title-gradient">
                EXPLORE
            </span>

            <br>

            PHOTO

        </h1>

        <p class="hero-description">

            A next-generation
            <strong>Computer Vision</strong>
            inspection platform that combines
            <strong>Deep Learning</strong>
            feature extraction with
            <strong>Machine Learning</strong>
            intelligence to analyze industrial products.

        </p>

        <div class="hero-stats">

            <div class="hero-stat">
                🧠 Vision:
                <span>MobileNetV2</span>
            </div>

            <div class="hero-stat">
                ⚡ Classifier:
                <span>XGBoost</span>
            </div>

            <div class="hero-stat">
                ◈ Features:
                <span>1280</span>
            </div>

            <div class="hero-stat">
                🎯 Task:
                <span>Defect Detection</span>
            </div>

        </div>

        <div class="hero-core"></div>

    </section>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SYSTEM OVERVIEW
# ============================================================

st.markdown(
    """
    <div class="section-header">

        <div>

            <div class="section-title">
                ◈ Intelligent Inspection Core
            </div>

            <div class="section-subtitle">
                The hybrid AI architecture behind Explore Photo
            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FEATURE CARDS
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.markdown(
        """
        <div class="feature-card">

            <div class="feature-icon">
                👁️
            </div>

            <div class="feature-title">
                Visual Intelligence
            </div>

            <div class="feature-text">
                MobileNetV2 analyzes the uploaded
                image and transforms visual information
                into a compact 1280-dimensional
                feature representation.
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with col2:

    st.markdown(
        """
        <div class="feature-card">

            <div class="feature-icon">
                ⚡
            </div>

            <div class="feature-title">
                Smart Classification
            </div>

            <div class="feature-text">
                XGBoost receives the extracted visual
                features and determines whether the
                inspected product is good or defective.
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with col3:

    st.markdown(
        """
        <div class="feature-card">

            <div class="feature-icon">
                🛡️
            </div>

            <div class="feature-title">
                Quality Intelligence
            </div>

            <div class="feature-text">
                The complete pipeline is designed for
                fast AI-assisted visual quality inspection
                with a clear prediction and confidence score.
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# ARCHITECTURE VISUAL
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:45px;
        padding:30px;
        border-radius:26px;
        background:
            linear-gradient(
                135deg,
                rgba(15,23,42,0.65),
                rgba(8,47,73,0.30)
            );
        border:1px solid rgba(148,163,184,0.10);
        backdrop-filter:blur(18px);
    ">

        <div style="
            text-align:center;
            color:#f8fafc;
            font-size:20px;
            font-weight:800;
            margin-bottom:28px;
        ">
            ◈ HYBRID AI PIPELINE
        </div>

        <div style="
            display:flex;
            align-items:center;
            justify-content:center;
            gap:12px;
            flex-wrap:wrap;
        ">

            <div style="
                padding:16px 20px;
                border-radius:16px;
                background:rgba(34,211,238,0.08);
                border:1px solid rgba(34,211,238,0.20);
                color:#67e8f9;
                font-weight:800;
            ">
                📷 IMAGE
            </div>

            <div style="
                color:#475569;
                font-size:24px;
            ">
                →
            </div>

            <div style="
                padding:16px 20px;
                border-radius:16px;
                background:rgba(124,58,237,0.10);
                border:1px solid rgba(124,58,237,0.22);
                color:#c4b5fd;
                font-weight:800;
            ">
                🧠 MOBILENETV2
            </div>

            <div style="
                color:#475569;
                font-size:24px;
            ">
                →
            </div>

            <div style="
                padding:16px 20px;
                border-radius:16px;
                background:rgba(52,211,153,0.08);
                border:1px solid rgba(52,211,153,0.20);
                color:#6ee7b7;
                font-weight:800;
            ">
                ◈ 1280 FEATURES
            </div>

            <div style="
                color:#475569;
                font-size:24px;
            ">
                →
            </div>

            <div style="
                padding:16px 20px;
                border-radius:16px;
                background:rgba(251,191,36,0.08);
                border:1px solid rgba(251,191,36,0.20);
                color:#fcd34d;
                font-weight:800;
            ">
                ⚡ XGBOOST
            </div>

            <div style="
                color:#475569;
                font-size:24px;
            ">
                →
            </div>

            <div style="
                padding:16px 20px;
                border-radius:16px;
                background:rgba(248,113,113,0.08);
                border:1px solid rgba(248,113,113,0.20);
                color:#fca5a5;
                font-weight:800;
            ">
                🎯 RESULT
            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LIVE SYSTEM METRICS
# ============================================================

st.markdown(
    """
    <div class="section-header">

        <div>

            <div class="section-title">
                ◉ System Intelligence
            </div>

            <div class="section-subtitle">
                Current AI architecture specifications
            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)


with metric_col1:

    st.metric(
        label="Vision Engine",
        value="MobileNetV2"
    )


with metric_col2:

    st.metric(
        label="ML Classifier",
        value="XGBoost"
    )


with metric_col3:

    st.metric(
        label="Feature Vector",
        value="1280"
    )


with metric_col4:

    st.metric(
        label="AI Mode",
        value="Hybrid"
    )


# ============================================================
# PART 1 END
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:55px;
        text-align:center;
        color:#334155;
        font-size:11px;
        letter-spacing:3px;
    ">
        EXPLORE PHOTO • AI INDUSTRIAL VISION LAB • SYSTEM INITIALIZED
    </div>
    """,
    unsafe_allow_html=True
)
# ============================================================
# 🚀 EXPLORE PHOTO AI
# PART 2 / 5
# IMAGE UPLOAD & AI SCANNER INTERFACE
# ============================================================


# ============================================================
# UPLOAD SECTION HEADER
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:55px;
        margin-bottom:25px;
        position:relative;
    ">

        <div style="
            display:inline-flex;
            align-items:center;
            gap:10px;
            padding:8px 15px;
            border-radius:100px;
            background:rgba(34,211,238,0.06);
            border:1px solid rgba(34,211,238,0.16);
            color:#67e8f9;
            font-size:11px;
            font-weight:800;
            letter-spacing:2px;
        ">

            <span style="
                width:7px;
                height:7px;
                border-radius:50%;
                background:#22d3ee;
                box-shadow:0 0 12px rgba(34,211,238,0.9);
            "></span>

            VISUAL INSPECTION

        </div>

        <div style="
            margin-top:15px;
            color:#f8fafc;
            font-size:30px;
            font-weight:900;
            letter-spacing:-1px;
        ">
            Upload Product
            <span style="
                color:#22d3ee;
            ">
                Photo
            </span>
        </div>

        <div style="
            margin-top:7px;
            color:#64748b;
            font-size:14px;
        ">
            Give the AI vision engine an image to inspect.
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CYBER UPLOAD CONTAINER
# ============================================================

st.markdown(
    """
    <div style="
        position:relative;
        overflow:hidden;
        min-height:250px;
        border-radius:30px;

        background:
            radial-gradient(
                circle at 50% 0%,
                rgba(34,211,238,0.10),
                transparent 45%
            ),

            linear-gradient(
                145deg,
                rgba(15,23,42,0.78),
                rgba(8,47,73,0.30)
            );

        border:
            1px solid
            rgba(34,211,238,0.14);

        box-shadow:
            0 30px 80px rgba(0,0,0,0.20),

            inset 0 1px 0
            rgba(255,255,255,0.05);

        backdrop-filter:blur(22px);
        -webkit-backdrop-filter:blur(22px);

        padding:35px;
    ">

        <!-- TOP SCANNER LINE -->

        <div style="
            position:absolute;
            top:0;
            left:0;
            width:100%;
            height:2px;

            background:
                linear-gradient(
                    90deg,
                    transparent,
                    #22d3ee,
                    #8b5cf6,
                    #22d3ee,
                    transparent
                );

            animation:
                shine 5s linear infinite;
        "></div>


        <!-- GRID -->

        <div style="
            position:absolute;
            inset:0;

            opacity:0.18;

            background-image:
                linear-gradient(
                    rgba(34,211,238,0.12) 1px,
                    transparent 1px
                ),

                linear-gradient(
                    90deg,
                    rgba(34,211,238,0.12) 1px,
                    transparent 1px
                );

            background-size:
                35px 35px;

            pointer-events:none;
        "></div>


        <!-- CENTER VISUAL -->

        <div style="
            position:relative;
            z-index:2;

            text-align:center;
            margin-bottom:25px;
        ">

            <div style="
                width:82px;
                height:82px;

                margin:0 auto 18px;

                display:flex;
                align-items:center;
                justify-content:center;

                border-radius:26px;

                background:
                    linear-gradient(
                        135deg,
                        rgba(34,211,238,0.12),
                        rgba(124,58,237,0.14)
                    );

                border:
                    1px solid
                    rgba(34,211,238,0.25);

                box-shadow:
                    0 0 40px
                    rgba(34,211,238,0.08);

                font-size:40px;

                animation:
                    float 5s ease-in-out infinite;
            ">
                📷
            </div>


            <div style="
                color:#f8fafc;
                font-size:20px;
                font-weight:800;
            ">
                AI Vision Input
            </div>


            <div style="
                color:#64748b;
                font-size:13px;
                margin-top:8px;
            ">
                JPG • JPEG • PNG
            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FILE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Drop your product image here",
    type=[
        "jpg",
        "jpeg",
        "png"
    ],
    label_visibility="collapsed"
)


# ============================================================
# UPLOAD STATUS
# ============================================================

if uploaded_file is None:

    st.markdown(
        """
        <div style="
            margin-top:-35px;
            position:relative;
            z-index:5;
            text-align:center;
            pointer-events:none;
        ">

            <div style="
                display:inline-block;
                padding:11px 22px;
                border-radius:14px;

                background:
                    rgba(2,6,23,0.85);

                border:
                    1px solid
                    rgba(34,211,238,0.15);

                color:#64748b;
                font-size:12px;
            ">
                Waiting for image input...
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )

else:

    st.markdown(
        """
        <div style="
            margin-top:15px;
            padding:13px 18px;
            border-radius:15px;

            background:
                rgba(52,211,153,0.06);

            border:
                1px solid
                rgba(52,211,153,0.18);

            color:#6ee7b7;
            font-size:13px;
            font-weight:700;

            text-align:center;
        ">

            ● IMAGE RECEIVED
            &nbsp;&nbsp;•
            &nbsp;&nbsp;
            VISION ENGINE READY

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# IMAGE PROCESSING
# ============================================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception:

        st.error(
            "Unable to read this image."
        )

        image = None


# ============================================================
# IMAGE PREVIEW AREA
# ============================================================

if uploaded_file is not None and image is not None:

    st.markdown(
        """
        <div style="
            margin-top:35px;
            margin-bottom:20px;

            display:flex;
            align-items:center;
            gap:12px;
        ">

            <div style="
                width:38px;
                height:38px;
                border-radius:12px;

                display:flex;
                align-items:center;
                justify-content:center;

                background:
                    rgba(124,58,237,0.10);

                border:
                    1px solid
                    rgba(124,58,237,0.20);

                color:#c4b5fd;
                font-size:18px;
            ">
                ◉
            </div>

            <div>

                <div style="
                    color:#f8fafc;
                    font-size:18px;
                    font-weight:800;
                ">
                    Image Preview
                </div>

                <div style="
                    color:#64748b;
                    font-size:12px;
                    margin-top:3px;
                ">
                    Visual data received by the inspection system
                </div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


    # ========================================================
    # PREVIEW COLUMNS
    # ========================================================

    preview_col1, preview_col2 = st.columns(
        [1.35, 1],
        gap="large"
    )


    # ========================================================
    # IMAGE CARD
    # ========================================================

    with preview_col1:

        st.markdown(
            """
            <div style="
                position:relative;
                overflow:hidden;

                padding:12px;

                border-radius:27px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(15,23,42,0.80),
                        rgba(8,47,73,0.32)
                    );

                border:
                    1px solid
                    rgba(148,163,184,0.12);

                box-shadow:
                    0 25px 70px
                    rgba(0,0,0,0.20);

                backdrop-filter:blur(18px);
            ">

                <div style="
                    position:absolute;
                    top:12px;
                    left:12px;
                    padding:7px 12px;

                    border-radius:10px;

                    background:
                        rgba(2,6,23,0.75);

                    border:
                        1px solid
                        rgba(34,211,238,0.18);

                    color:#67e8f9;

                    font-size:10px;

                    font-weight:800;

                    letter-spacing:1.5px;

                    z-index:5;
                ">
                    LIVE PREVIEW
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


        st.image(
            image,
            use_container_width=True
        )


    # ========================================================
    # IMAGE INFORMATION CARD
    # ========================================================

    with preview_col2:

        width, height = image.size

        aspect_ratio = (
            width / height
            if height != 0
            else 0
        )


        st.markdown(
            """
            <div style="
                padding:25px;

                border-radius:27px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(15,23,42,0.76),
                        rgba(8,47,73,0.28)
                    );

                border:
                    1px solid
                    rgba(148,163,184,0.10);

                backdrop-filter:blur(18px);

                box-shadow:
                    0 25px 70px
                    rgba(0,0,0,0.16);
            ">

                <div style="
                    color:#f8fafc;
                    font-size:18px;
                    font-weight:800;
                    margin-bottom:22px;
                ">
                    Image Intelligence
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # IMAGE METRICS
        # ====================================================

        info1, info2 = st.columns(2)


        with info1:

            st.metric(
                "Width",
                f"{width}px"
            )


        with info2:

            st.metric(
                "Height",
                f"{height}px"
            )


        info3, info4 = st.columns(2)


        with info3:

            st.metric(
                "Channels",
                "RGB"
            )


        with info4:

            st.metric(
                "Format",
                image.format
                if image.format
                else "Image"
            )


        st.markdown(
            f"""
            <div style="
                margin-top:18px;
                padding:16px;

                border-radius:16px;

                background:
                    rgba(34,211,238,0.04);

                border:
                    1px solid
                    rgba(34,211,238,0.10);
            ">

                <div style="
                    color:#64748b;
                    font-size:11px;
                    margin-bottom:7px;
                    letter-spacing:1px;
                ">
                    ASPECT RATIO
                </div>

                <div style="
                    color:#67e8f9;
                    font-size:21px;
                    font-weight:900;
                ">
                    {aspect_ratio:.2f}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# AI SCANNER VISUAL
# ============================================================

if uploaded_file is not None and image is not None:

    st.markdown(
        """
        <div style="
            margin-top:35px;
            position:relative;
            overflow:hidden;

            min-height:125px;

            border-radius:25px;

            background:
                radial-gradient(
                    circle at center,
                    rgba(34,211,238,0.08),
                    transparent 55%
                ),

                rgba(2,6,23,0.55);

            border:
                1px solid
                rgba(34,211,238,0.10);

            display:flex;
            align-items:center;
            justify-content:center;
        ">

            <div style="
                position:absolute;
                width:100%;
                height:1px;

                top:50%;

                background:
                    linear-gradient(
                        90deg,
                        transparent,
                        rgba(34,211,238,0.35),
                        #22d3ee,
                        rgba(34,211,238,0.35),
                        transparent
                    );

                animation:
                    wave 4s ease-in-out infinite;
            "></div>


            <div style="
                position:relative;
                z-index:2;

                display:flex;
                align-items:center;
                gap:12px;

                padding:13px 20px;

                border-radius:14px;

                background:
                    rgba(2,6,23,0.88);

                border:
                    1px solid
                    rgba(34,211,238,0.20);

                box-shadow:
                    0 0 30px
                    rgba(34,211,238,0.07);
            ">

                <span style="
                    width:9px;
                    height:9px;
                    border-radius:50%;
                    background:#22d3ee;

                    box-shadow:
                        0 0 15px
                        rgba(34,211,238,0.9);

                    animation:
                        pulse 1.4s infinite;
                "></span>

                <span style="
                    color:#67e8f9;
                    font-size:12px;
                    font-weight:800;
                    letter-spacing:1.5px;
                ">
                    VISION SENSOR LOCKED
                </span>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# INSPECTION CONTROL PANEL
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:40px;
        margin-bottom:18px;

        color:#f8fafc;
        font-size:20px;
        font-weight:800;
    ">
        ⚡ Inspection Control
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CONTROL PANEL
# ============================================================

control_col1, control_col2 = st.columns(
    [1.7, 1],
    gap="large"
)


# ============================================================
# ENGINE STATUS
# ============================================================

with control_col1:

    st.markdown(
        """
        <div style="
            min-height:120px;

            padding:22px;

            border-radius:22px;

            background:
                linear-gradient(
                    135deg,
                    rgba(15,23,42,0.75),
                    rgba(8,47,73,0.28)
                );

            border:
                1px solid
                rgba(148,163,184,0.10);

            backdrop-filter:blur(18px);
        ">

            <div style="
                display:flex;
                align-items:center;
                justify-content:space-between;
            ">

                <div>

                    <div style="
                        color:#64748b;
                        font-size:11px;
                        font-weight:800;
                        letter-spacing:1.5px;
                    ">
                        INSPECTION ENGINE
                    </div>

                    <div style="
                        margin-top:8px;
                        color:#f8fafc;
                        font-size:19px;
                        font-weight:800;
                    ">
                        Hybrid AI Vision
                    </div>

                </div>


                <div style="
                    display:flex;
                    align-items:center;
                    gap:8px;

                    padding:9px 13px;

                    border-radius:12px;

                    background:
                        rgba(52,211,153,0.07);

                    border:
                        1px solid
                        rgba(52,211,153,0.15);

                    color:#6ee7b7;

                    font-size:11px;
                    font-weight:800;
                ">

                    <span style="
                        width:7px;
                        height:7px;
                        border-radius:50%;
                        background:#34d399;

                        box-shadow:
                            0 0 10px
                            rgba(52,211,153,0.8);
                    "></span>

                    READY

                </div>

            </div>


            <div style="
                margin-top:18px;
                height:4px;
                border-radius:20px;

                background:
                    rgba(51,65,85,0.45);

                overflow:hidden;
            ">

                <div style="
                    width:100%;
                    height:100%;

                    border-radius:20px;

                    background:
                        linear-gradient(
                            90deg,
                            #22d3ee,
                            #8b5cf6
                        );

                    box-shadow:
                        0 0 12px
                        rgba(34,211,238,0.45);
                "></div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# INSPECT BUTTON
# ============================================================

with control_col2:

    inspect_clicked = st.button(
        "🔬  START AI INSPECTION",
        use_container_width=True,
        disabled=(
            uploaded_file is None
            or image is None
        )
    )


# ============================================================
# SCAN START STATE
# ============================================================

if inspect_clicked:

    st.session_state[
        "inspection_started"
    ] = True

    st.session_state[
        "inspection_image_name"
    ] = uploaded_file.name


# ============================================================
# PREPARE INSPECTION AREA
# ============================================================

if st.session_state.get(
    "inspection_started",
    False
):

    st.markdown(
        """
        <div style="
            margin-top:30px;
            padding:18px;

            border-radius:18px;

            text-align:center;

            background:
                rgba(34,211,238,0.05);

            border:
                1px solid
                rgba(34,211,238,0.15);

            color:#67e8f9;

            font-size:12px;

            font-weight:800;

            letter-spacing:1.5px;
        ">

            ◉ INSPECTION REQUEST ACCEPTED
            &nbsp;&nbsp;•
            &nbsp;&nbsp;
            INITIALIZING VISION PIPELINE...

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# CURRENT IMAGE SESSION INFORMATION
# ============================================================

if uploaded_file is not None:

    st.session_state[
        "current_uploaded_file"
    ] = uploaded_file


# ============================================================
# PART 2 VISUAL END
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:60px;
        padding:22px;

        border-radius:20px;

        background:
            rgba(15,23,42,0.40);

        border:
            1px solid
            rgba(148,163,184,0.06);

        text-align:center;
    ">

        <div style="
            color:#334155;
            font-size:10px;
            letter-spacing:3px;
            font-weight:700;
        ">
            VISUAL INPUT MODULE
            •
            READY
            •
            PART 02
        </div>

    </div>
    """,
    unsafe_allow_html=True
)
# ============================================================
# 🚀 EXPLORE PHOTO AI
# PART 3 / 5
# AI VISION ENGINE + PREDICTION PIPELINE
# ============================================================


# ============================================================
# MODEL LOADING ENGINE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_ai_models():

    try:

        # ----------------------------------------------------
        # Load XGBoost Classifier
        # ----------------------------------------------------

        xgb_model = joblib.load(
            MODEL_PATH
        )

        # ----------------------------------------------------
        # Load ONNX Vision Model
        # ----------------------------------------------------

        session = ort.InferenceSession(
            ONNX_PATH,
            providers=[
                "CPUExecutionProvider"
            ]
        )

        # ----------------------------------------------------
        # Get ONNX Input Information
        # ----------------------------------------------------

        input_name = session.get_inputs()[0].name

        input_shape = session.get_inputs()[0].shape

        output_name = session.get_outputs()[0].name

        return (
            xgb_model,
            session,
            input_name,
            input_shape,
            output_name,
            None
        )

    except Exception as e:

        return (
            None,
            None,
            None,
            None,
            None,
            str(e)
        )


# ============================================================
# LOAD AI ENGINE
# ============================================================

(
    xgb_model,
    vision_session,
    vision_input_name,
    vision_input_shape,
    vision_output_name,
    model_error
) = load_ai_models()


# ============================================================
# AI ENGINE STATUS
# ============================================================

if model_error is not None:

    st.error(
        "⚠️ AI Engine could not be initialized."
    )

    with st.expander(
        "Show technical information"
    ):

        st.code(
            model_error
        )


# ============================================================
# IMAGE PREPROCESSING FUNCTION
# ============================================================

def preprocess_image(
    input_image
):

    # --------------------------------------------------------
    # Convert to RGB
    # --------------------------------------------------------

    input_image = input_image.convert(
        "RGB"
    )

    # --------------------------------------------------------
    # Resize to MobileNetV2 Input
    # --------------------------------------------------------

    input_image = input_image.resize(
        (224, 224)
    )

    # --------------------------------------------------------
    # Convert to NumPy
    # --------------------------------------------------------

    image_array = np.asarray(
        input_image,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # MobileNetV2 Preprocessing
    #
    # Equivalent to:
    #
    # preprocess_input()
    #
    # Pixel range:
    # 0 → 255
    #
    # becomes:
    # -1 → +1
    # --------------------------------------------------------

    image_array = (
        image_array / 127.5
    ) - 1.0

    # --------------------------------------------------------
    # Add Batch Dimension
    # --------------------------------------------------------

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# FEATURE EXTRACTION FUNCTION
# ============================================================

def extract_visual_features(
    input_image
):

    # --------------------------------------------------------
    # Safety Check
    # --------------------------------------------------------

    if vision_session is None:

        raise RuntimeError(
            "ONNX Vision Engine is not available."
        )

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    processed_image = preprocess_image(
        input_image
    )

    # --------------------------------------------------------
    # ONNX Inference
    # --------------------------------------------------------

    outputs = vision_session.run(
        None,
        {
            vision_input_name:
            processed_image
        }
    )

    # --------------------------------------------------------
    # Get Feature Vector
    # --------------------------------------------------------

    features = outputs[0]

    # --------------------------------------------------------
    # Flatten Feature Vector
    # --------------------------------------------------------

    features = np.asarray(
        features,
        dtype=np.float32
    )

    features = features.reshape(
        features.shape[0],
        -1
    )

    return features


# ============================================================
# XGBOOST PREDICTION FUNCTION
# ============================================================

def predict_defect(
    features
):

    # --------------------------------------------------------
    # Safety Check
    # --------------------------------------------------------

    if xgb_model is None:

        raise RuntimeError(
            "XGBoost model is not available."
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = xgb_model.predict(
        features
    )

    # --------------------------------------------------------
    # Probability
    # --------------------------------------------------------

    probabilities = xgb_model.predict_proba(
        features
    )

    predicted_class = int(
        prediction[0]
    )

    class_probabilities = probabilities[0]

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = float(
        class_probabilities[
            predicted_class
        ]
    )

    return (
        predicted_class,
        class_probabilities,
        confidence
    )


# ============================================================
# RESULT LABEL FUNCTION
# ============================================================

def get_result_information(
    predicted_class
):

    # --------------------------------------------------------
    # Dataset Encoding
    #
    # 0 = Bad
    # 1 = Good
    # --------------------------------------------------------

    if predicted_class == 1:

        return {
            "label": "GOOD",
            "title": "PRODUCT PASSED",
            "icon": "✓",
            "description":
                "The AI system did not detect a significant "
                "visual defect in this product.",
            "status":
                "QUALITY APPROVED"
        }

    else:

        return {
            "label": "BAD",
            "title": "DEFECT DETECTED",
            "icon": "!",
            "description":
                "The AI system detected visual patterns "
                "associated with a defective product.",
            "status":
                "QUALITY REVIEW REQUIRED"
        }


# ============================================================
# AI SCANNING ANIMATION
# ============================================================

def show_scanning_animation():

    st.markdown(
        """
        <div style="
            margin-top:30px;

            position:relative;
            overflow:hidden;

            min-height:330px;

            border-radius:30px;

            background:
                radial-gradient(
                    circle at center,
                    rgba(34,211,238,0.09),
                    transparent 45%
                ),

                linear-gradient(
                    145deg,
                    rgba(2,6,23,0.94),
                    rgba(8,47,73,0.45)
                );

            border:
                1px solid
                rgba(34,211,238,0.18);

            box-shadow:
                0 30px 100px
                rgba(0,0,0,0.35);

            display:flex;
            align-items:center;
            justify-content:center;

        ">

            <!-- GRID -->

            <div style="
                position:absolute;
                inset:0;

                background-image:
                    linear-gradient(
                        rgba(34,211,238,0.08) 1px,
                        transparent 1px
                    ),

                    linear-gradient(
                        90deg,
                        rgba(34,211,238,0.08) 1px,
                        transparent 1px
                    );

                background-size:
                    28px 28px;

                opacity:0.35;
            "></div>


            <!-- OUTER RING -->

            <div style="
                position:absolute;

                width:190px;
                height:190px;

                border-radius:50%;

                border:
                    1px solid
                    rgba(34,211,238,0.20);

                animation:
                    pulse 2.5s infinite;
            "></div>


            <!-- SECOND RING -->

            <div style="
                position:absolute;

                width:145px;
                height:145px;

                border-radius:50%;

                border:
                    1px dashed
                    rgba(139,92,246,0.35);

                animation:
                    rotate 7s linear infinite;
            "></div>


            <!-- CENTER -->

            <div style="
                position:relative;
                z-index:5;

                text-align:center;
            ">

                <div style="
                    font-size:58px;

                    filter:
                        drop-shadow(
                            0 0 20px
                            rgba(34,211,238,0.7)
                        );

                    animation:
                        float 2s ease-in-out infinite;
                ">
                    🧠
                </div>


                <div style="
                    margin-top:15px;

                    color:#67e8f9;

                    font-size:18px;

                    font-weight:900;

                    letter-spacing:3px;
                ">
                    ANALYZING
                </div>


                <div style="
                    margin-top:8px;

                    color:#64748b;

                    font-size:12px;

                    letter-spacing:1.5px;
                ">
                    AI VISION ENGINE ACTIVE
                </div>

            </div>


            <!-- SCAN LINE -->

            <div style="
                position:absolute;

                left:8%;
                right:8%;

                height:2px;

                background:
                    linear-gradient(
                        90deg,
                        transparent,
                        #22d3ee,
                        #ffffff,
                        #22d3ee,
                        transparent
                    );

                box-shadow:
                    0 0 20px
                    rgba(34,211,238,0.8);

                animation:
                    scannerMove 2.2s
                    ease-in-out infinite;
            "></div>

        </div>

        <style>

        @keyframes scannerMove {

            0% {
                top:15%;
                opacity:0;
            }

            15% {
                opacity:1;
            }

            50% {
                opacity:1;
            }

            85% {
                opacity:1;
            }

            100% {
                top:85%;
                opacity:0;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# TECHNICAL ANALYSIS PANEL
# ============================================================

def show_analysis_details(
    features,
    probabilities,
    confidence
):

    feature_count = features.shape[1]

    bad_probability = float(
        probabilities[0]
    )

    good_probability = float(
        probabilities[1]
    )

    st.markdown(
        """
        <div style="
            margin-top:35px;
            margin-bottom:20px;

            color:#f8fafc;

            font-size:20px;

            font-weight:800;
        ">
            ◈ AI Analysis Details
        </div>
        """,
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # Analysis Cards
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)


    with col1:

        st.markdown(
            f"""
            <div style="
                padding:22px;

                min-height:150px;

                border-radius:22px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(34,211,238,0.07),
                        rgba(15,23,42,0.65)
                    );

                border:
                    1px solid
                    rgba(34,211,238,0.13);
            ">

                <div style="
                    font-size:28px;
                ">
                    🧠
                </div>

                <div style="
                    margin-top:13px;
                    color:#64748b;
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:1px;
                ">
                    FEATURE SPACE
                </div>

                <div style="
                    margin-top:6px;
                    color:#67e8f9;
                    font-size:27px;
                    font-weight:900;
                ">
                    {feature_count}
                </div>

                <div style="
                    color:#475569;
                    font-size:11px;
                    margin-top:4px;
                ">
                    extracted visual features
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    with col2:

        st.markdown(
            f"""
            <div style="
                padding:22px;

                min-height:150px;

                border-radius:22px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(139,92,246,0.07),
                        rgba(15,23,42,0.65)
                    );

                border:
                    1px solid
                    rgba(139,92,246,0.13);
            ">

                <div style="
                    font-size:28px;
                ">
                    ⚡
                </div>

                <div style="
                    margin-top:13px;
                    color:#64748b;
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:1px;
                ">
                    MODEL CONFIDENCE
                </div>

                <div style="
                    margin-top:6px;
                    color:#c4b5fd;
                    font-size:27px;
                    font-weight:900;
                ">
                    {confidence * 100:.2f}%
                </div>

                <div style="
                    color:#475569;
                    font-size:11px;
                    margin-top:4px;
                ">
                    prediction certainty
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    with col3:

        st.markdown(
            f"""
            <div style="
                padding:22px;

                min-height:150px;

                border-radius:22px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(52,211,153,0.07),
                        rgba(15,23,42,0.65)
                    );

                border:
                    1px solid
                    rgba(52,211,153,0.13);
            ">

                <div style="
                    font-size:28px;
                ">
                    📊
                </div>

                <div style="
                    margin-top:13px;
                    color:#64748b;
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:1px;
                ">
                    FEATURE ENGINE
                </div>

                <div style="
                    margin-top:6px;
                    color:#6ee7b7;
                    font-size:21px;
                    font-weight:900;
                ">
                    ONNX
                </div>

                <div style="
                    color:#475569;
                    font-size:11px;
                    margin-top:4px;
                ">
                    optimized inference
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # PROBABILITY BARS
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:25px;
            padding:25px;

            border-radius:24px;

            background:
                rgba(15,23,42,0.60);

            border:
                1px solid
                rgba(148,163,184,0.08);

            backdrop-filter:
                blur(15px);
        ">

            <div style="
                color:#f8fafc;
                font-size:16px;
                font-weight:800;
                margin-bottom:20px;
            ">
                Prediction Probability
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # BAD PROBABILITY
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div style="
            margin-top:-5px;
            padding:0 25px 10px;
        ">

            <div style="
                display:flex;
                justify-content:space-between;
                margin-bottom:7px;
            ">

                <span style="
                    color:#94a3b8;
                    font-size:12px;
                    font-weight:700;
                ">
                    ⚠️ DEFECTIVE
                </span>

                <span style="
                    color:#fca5a5;
                    font-size:12px;
                    font-weight:800;
                ">
                    {bad_probability * 100:.2f}%
                </span>

            </div>

            <div style="
                width:100%;
                height:8px;

                border-radius:20px;

                background:#1e293b;

                overflow:hidden;
            ">

                <div style="
                    width:{bad_probability * 100}%;

                    height:100%;

                    border-radius:20px;

                    background:
                        linear-gradient(
                            90deg,
                            #ef4444,
                            #fb7185
                        );

                    box-shadow:
                        0 0 15px
                        rgba(239,68,68,0.35);
                "></div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # GOOD PROBABILITY
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div style="
            padding:0 25px 25px;
        ">

            <div style="
                display:flex;
                justify-content:space-between;
                margin-bottom:7px;
            ">

                <span style="
                    color:#94a3b8;
                    font-size:12px;
                    font-weight:700;
                ">
                    ✓ QUALITY PASSED
                </span>

                <span style="
                    color:#6ee7b7;
                    font-size:12px;
                    font-weight:800;
                ">
                    {good_probability * 100:.2f}%
                </span>

            </div>

            <div style="
                width:100%;
                height:8px;

                border-radius:20px;

                background:#1e293b;

                overflow:hidden;
            ">

                <div style="
                    width:{good_probability * 100}%;

                    height:100%;

                    border-radius:20px;

                    background:
                        linear-gradient(
                            90deg,
                            #10b981,
                            #34d399
                        );

                    box-shadow:
                        0 0 15px
                        rgba(52,211,153,0.35);
                "></div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# EXECUTE AI INSPECTION
# ============================================================

if inspect_clicked:

    # --------------------------------------------------------
    # Check AI Models
    # --------------------------------------------------------

    if model_error is not None:

        st.error(
            "The AI models could not be loaded. "
            "Please verify the files inside the models folder."
        )

    elif image is None:

        st.warning(
            "Please upload a valid image first."
        )

    else:

        # ----------------------------------------------------
        # Start Scanner
        # ----------------------------------------------------

        show_scanning_animation()

        # ----------------------------------------------------
        # AI Processing
        # ----------------------------------------------------

        with st.spinner(
            "Extracting visual intelligence..."
        ):

            try:

                # ============================================
                # STEP 1
                # Image preprocessing
                # ============================================

                processed_image = preprocess_image(
                    image
                )


                # ============================================
                # STEP 2
                # ONNX inference
                # ============================================

                onnx_outputs = vision_session.run(
                    None,
                    {
                        vision_input_name:
                        processed_image
                    }
                )


                # ============================================
                # STEP 3
                # Feature extraction
                # ============================================

                extracted_features = np.asarray(
                    onnx_outputs[0],
                    dtype=np.float32
                )


                extracted_features = (
                    extracted_features.reshape(
                        extracted_features.shape[0],
                        -1
                    )
                )


                # ============================================
                # STEP 4
                # XGBoost prediction
                # ============================================

                (
                    predicted_class,
                    probabilities,
                    confidence
                ) = predict_defect(
                    extracted_features
                )


                # ============================================
                # STEP 5
                # Result information
                # ============================================

                result_info = (
                    get_result_information(
                        predicted_class
                    )
                )


                # ============================================
                # SAVE RESULT TO SESSION
                # ============================================

                st.session_state[
                    "prediction"
                ] = predicted_class

                st.session_state[
                    "probabilities"
                ] = probabilities

                st.session_state[
                    "confidence"
                ] = confidence

                st.session_state[
                    "features"
                ] = extracted_features

                st.session_state[
                    "result_info"
                ] = result_info

                st.session_state[
                    "analysis_complete"
                ] = True

            except Exception as e:

                st.session_state[
                    "analysis_complete"
                ] = False

                st.error(
                    "AI analysis failed."
                )

                with st.expander(
                    "Technical Error"
                ):

                    st.code(
                        str(e)
                    )


# ============================================================
# DISPLAY ANALYSIS RESULTS
# ============================================================

if (
    st.session_state.get(
        "analysis_complete",
        False
    )
    and
    "result_info" in st.session_state
):

    prediction = (
        st.session_state[
            "prediction"
        ]
    )

    probabilities = (
        st.session_state[
            "probabilities"
        ]
    )

    confidence = (
        st.session_state[
            "confidence"
        ]
    )

    extracted_features = (
        st.session_state[
            "features"
        ]
    )

    result_info = (
        st.session_state[
            "result_info"
        ]
    )


    # ========================================================
    # RESULT HEADER
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:40px;
            margin-bottom:20px;

            color:#f8fafc;

            font-size:21px;

            font-weight:900;
        ">
            🎯 Inspection Result
        </div>
        """,
        unsafe_allow_html=True
    )


    # ========================================================
    # GOOD RESULT
    # ========================================================

    if prediction == 1:

        st.markdown(
            f"""
            <div style="
                position:relative;
                overflow:hidden;

                padding:35px;

                border-radius:30px;

                background:
                    radial-gradient(
                        circle at 90% 20%,
                        rgba(52,211,153,0.12),
                        transparent 35%
                    ),

                    linear-gradient(
                        135deg,
                        rgba(6,78,59,0.30),
                        rgba(15,23,42,0.80)
                    );

                border:
                    1px solid
                    rgba(52,211,153,0.25);

                box-shadow:
                    0 30px 90px
                    rgba(16,185,129,0.08);

            ">

                <div style="
                    position:absolute;
                    top:-70px;
                    right:-70px;

                    width:180px;
                    height:180px;

                    border-radius:50%;

                    border:
                        1px solid
                        rgba(52,211,153,0.15);

                    animation:
                        pulse 3s infinite;
                "></div>


                <div style="
                    display:flex;
                    align-items:center;
                    gap:22px;
                ">

                    <div style="
                        width:75px;
                        height:75px;

                        border-radius:24px;

                        display:flex;
                        align-items:center;
                        justify-content:center;

                        background:
                            rgba(52,211,153,0.10);

                        border:
                            1px solid
                            rgba(52,211,153,0.25);

                        color:#6ee7b7;

                        font-size:40px;

                        font-weight:900;

                        box-shadow:
                            0 0 35px
                            rgba(52,211,153,0.12);
                    ">
                        ✓
                    </div>


                    <div>

                        <div style="
                            color:#6ee7b7;

                            font-size:13px;

                            font-weight:800;

                            letter-spacing:2px;
                        ">
                            QUALITY APPROVED
                        </div>

                        <div style="
                            margin-top:6px;

                            color:#f8fafc;

                            font-size:32px;

                            font-weight:900;
                        ">
                            PRODUCT PASSED
                        </div>

                        <div style="
                            margin-top:8px;

                            color:#94a3b8;

                            font-size:13px;

                            line-height:1.7;
                        ">
                            No significant visual defect
                            pattern was detected.
                        </div>

                    </div>

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # BAD RESULT
    # ========================================================

    else:

        st.markdown(
            f"""
            <div style="
                position:relative;
                overflow:hidden;

                padding:35px;

                border-radius:30px;

                background:
                    radial-gradient(
                        circle at 90% 20%,
                        rgba(239,68,68,0.13),
                        transparent 35%
                    ),

                    linear-gradient(
                        135deg,
                        rgba(127,29,29,0.30),
                        rgba(15,23,42,0.80)
                    );

                border:
                    1px solid
                    rgba(248,113,113,0.25);

                box-shadow:
                    0 30px 90px
                    rgba(239,68,68,0.08);

            ">

                <div style="
                    position:absolute;
                    top:-70px;
                    right:-70px;

                    width:180px;
                    height:180px;

                    border-radius:50%;

                    border:
                        1px solid
                        rgba(248,113,113,0.15);

                    animation:
                        pulse 3s infinite;
                "></div>


                <div style="
                    display:flex;
                    align-items:center;
                    gap:22px;
                ">

                    <div style="
                        width:75px;
                        height:75px;

                        border-radius:24px;

                        display:flex;
                        align-items:center;
                        justify-content:center;

                        background:
                            rgba(239,68,68,0.10);

                        border:
                            1px solid
                            rgba(248,113,113,0.25);

                        color:#fca5a5;

                        font-size:40px;

                        font-weight:900;

                        box-shadow:
                            0 0 35px
                            rgba(239,68,68,0.12);
                    ">
                        !
                    </div>


                    <div>

                        <div style="
                            color:#fca5a5;

                            font-size:13px;

                            font-weight:800;

                            letter-spacing:2px;
                        ">
                            QUALITY REVIEW REQUIRED
                        </div>

                        <div style="
                            margin-top:6px;

                            color:#f8fafc;

                            font-size:32px;

                            font-weight:900;
                        ">
                            DEFECT DETECTED
                        </div>

                        <div style="
                            margin-top:8px;

                            color:#94a3b8;

                            font-size:13px;

                            line-height:1.7;
                        ">
                            The AI detected visual patterns
                            associated with a defective product.
                        </div>

                    </div>

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # ANALYSIS DETAILS
    # ========================================================

    show_analysis_details(
        extracted_features,
        probabilities,
        confidence
    )


# ============================================================
# END OF PART 3
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:65px;
        text-align:center;
        color:#334155;
        font-size:10px;
        letter-spacing:3px;
        font-weight:700;
    ">
        AI VISION ENGINE
        •
        ONNX INFERENCE
        •
        XGBOOST CLASSIFICATION
        •
        PART 03
    </div>
    """,
    unsafe_allow_html=True
)
# ============================================================
# 🚀 EXPLORE PHOTO AI
# PART 4 / 5
# ADVANCED AI ANALYTICS DASHBOARD
# ============================================================


# ============================================================
# INITIALIZE HISTORY
# ============================================================

if "prediction_history" not in st.session_state:

    st.session_state[
        "prediction_history"
    ] = []


# ============================================================
# SAVE CURRENT PREDICTION TO HISTORY
# ============================================================

if (
    st.session_state.get(
        "analysis_complete",
        False
    )
    and
    "prediction_history" in st.session_state
):

    current_name = st.session_state.get(
        "inspection_image_name",
        "Unknown Image"
    )

    current_prediction = st.session_state.get(
        "prediction",
        None
    )

    current_confidence = st.session_state.get(
        "confidence",
        0
    )


    # --------------------------------------------------------
    # Prevent duplicate history entries
    # --------------------------------------------------------

    already_saved = False

    for item in st.session_state[
        "prediction_history"
    ]:

        if (
            item["name"] == current_name
            and
            abs(
                item["confidence"]
                -
                current_confidence
            ) < 0.000001
        ):

            already_saved = True

            break


    if not already_saved:

        st.session_state[
            "prediction_history"
        ].append(
            {
                "name":
                    current_name,

                "prediction":
                    "GOOD"
                    if current_prediction == 1
                    else "BAD",

                "confidence":
                    current_confidence,

                "status":
                    "PASSED"
                    if current_prediction == 1
                    else "REVIEW"
            }
        )


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:70px;
        margin-bottom:30px;
        position:relative;
    ">

        <div style="
            display:inline-flex;
            align-items:center;
            gap:9px;

            padding:8px 15px;

            border-radius:100px;

            background:
                rgba(139,92,246,0.07);

            border:
                1px solid
                rgba(139,92,246,0.18);

            color:#c4b5fd;

            font-size:10px;

            font-weight:900;

            letter-spacing:2px;
        ">

            <span style="
                width:7px;
                height:7px;

                border-radius:50%;

                background:#8b5cf6;

                box-shadow:
                    0 0 13px
                    rgba(139,92,246,0.9);
            "></span>

            AI DECISION CENTER

        </div>


        <div style="
            margin-top:15px;

            color:#f8fafc;

            font-size:30px;

            font-weight:900;

            letter-spacing:-1px;
        ">

            Intelligence
            <span style="
                color:#a78bfa;
            ">
                Dashboard
            </span>

        </div>


        <div style="
            margin-top:8px;

            color:#64748b;

            font-size:13px;
        ">

            Real-time interpretation of the computer vision pipeline.

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD ONLY AFTER ANALYSIS
# ============================================================

if st.session_state.get(
    "analysis_complete",
    False
):

    prediction = st.session_state.get(
        "prediction",
        0
    )

    confidence = st.session_state.get(
        "confidence",
        0
    )

    probabilities = st.session_state.get(
        "probabilities",
        [0, 0]
    )

    extracted_features = st.session_state.get(
        "features",
        np.zeros((1, 1280))
    )


    # ========================================================
    # TOP KPI CARDS
    # ========================================================

    total_scans = len(
        st.session_state[
            "prediction_history"
        ]
    )


    good_count = sum(
        1
        for item in
        st.session_state[
            "prediction_history"
        ]
        if item["prediction"] == "GOOD"
    )


    bad_count = sum(
        1
        for item in
        st.session_state[
            "prediction_history"
        ]
        if item["prediction"] == "BAD"
    )


    kpi1, kpi2, kpi3, kpi4 = st.columns(
        4,
        gap="medium"
    )


    # ========================================================
    # KPI 1
    # ========================================================

    with kpi1:

        st.markdown(
            f"""
            <div style="
                min-height:150px;

                padding:23px;

                border-radius:24px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(34,211,238,0.07),
                        rgba(15,23,42,0.75)
                    );

                border:
                    1px solid
                    rgba(34,211,238,0.13);

                box-shadow:
                    0 15px 45px
                    rgba(0,0,0,0.12);
            ">

                <div style="
                    font-size:27px;
                ">
                    🔎
                </div>

                <div style="
                    margin-top:12px;

                    color:#64748b;

                    font-size:10px;

                    font-weight:900;

                    letter-spacing:1.5px;
                ">
                    TOTAL SCANS
                </div>

                <div style="
                    margin-top:5px;

                    color:#67e8f9;

                    font-size:30px;

                    font-weight:900;
                ">
                    {total_scans}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # KPI 2
    # ========================================================

    with kpi2:

        st.markdown(
            f"""
            <div style="
                min-height:150px;

                padding:23px;

                border-radius:24px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(52,211,153,0.07),
                        rgba(15,23,42,0.75)
                    );

                border:
                    1px solid
                    rgba(52,211,153,0.13);
            ">

                <div style="
                    font-size:27px;
                ">
                    ✓
                </div>

                <div style="
                    margin-top:12px;

                    color:#64748b;

                    font-size:10px;

                    font-weight:900;

                    letter-spacing:1.5px;
                ">
                    PASSED
                </div>

                <div style="
                    margin-top:5px;

                    color:#6ee7b7;

                    font-size:30px;

                    font-weight:900;
                ">
                    {good_count}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # KPI 3
    # ========================================================

    with kpi3:

        st.markdown(
            f"""
            <div style="
                min-height:150px;

                padding:23px;

                border-radius:24px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(248,113,113,0.07),
                        rgba(15,23,42,0.75)
                    );

                border:
                    1px solid
                    rgba(248,113,113,0.13);
            ">

                <div style="
                    font-size:27px;
                ">
                    ⚠
                </div>

                <div style="
                    margin-top:12px;

                    color:#64748b;

                    font-size:10px;

                    font-weight:900;

                    letter-spacing:1.5px;
                ">
                    NEEDS REVIEW
                </div>

                <div style="
                    margin-top:5px;

                    color:#fca5a5;

                    font-size:30px;

                    font-weight:900;
                ">
                    {bad_count}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # KPI 4
    # ========================================================

    with kpi4:

        st.markdown(
            f"""
            <div style="
                min-height:150px;

                padding:23px;

                border-radius:24px;

                background:
                    linear-gradient(
                        145deg,
                        rgba(139,92,246,0.07),
                        rgba(15,23,42,0.75)
                    );

                border:
                    1px solid
                    rgba(139,92,246,0.13);
            ">

                <div style="
                    font-size:27px;
                ">
                    ⚡
                </div>

                <div style="
                    margin-top:12px;

                    color:#64748b;

                    font-size:10px;

                    font-weight:900;

                    letter-spacing:1.5px;
                ">
                    CONFIDENCE
                </div>

                <div style="
                    margin-top:5px;

                    color:#c4b5fd;

                    font-size:30px;

                    font-weight:900;
                ">
                    {confidence * 100:.1f}%
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # MAIN ANALYTICS AREA
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:40px;
            margin-bottom:20px;

            color:#f8fafc;

            font-size:20px;

            font-weight:900;
        ">
            ◈ Prediction Intelligence
        </div>
        """,
        unsafe_allow_html=True
    )


    analytics_left, analytics_right = st.columns(
        [1.15, 1],
        gap="large"
    )


    # ========================================================
    # CONFIDENCE GAUGE
    # ========================================================

    with analytics_left:

        confidence_percent = (
            confidence * 100
        )


        st.markdown(
            f"""
            <div style="
                min-height:350px;

                padding:30px;

                border-radius:28px;

                background:
                    radial-gradient(
                        circle at center,
                        rgba(34,211,238,0.08),
                        transparent 45%
                    ),

                    rgba(15,23,42,0.67);

                border:
                    1px solid
                    rgba(148,163,184,0.09);

                position:relative;

                overflow:hidden;
            ">

                <div style="
                    color:#94a3b8;

                    font-size:11px;

                    font-weight:900;

                    letter-spacing:2px;

                    text-align:center;
                ">
                    AI CONFIDENCE
                </div>


                <div style="
                    width:220px;
                    height:220px;

                    margin:30px auto 20px;

                    border-radius:50%;

                    display:flex;

                    align-items:center;

                    justify-content:center;

                    background:
                        conic-gradient(
                            #22d3ee
                            {confidence_percent}%,

                            rgba(51,65,85,0.45)
                            {confidence_percent}%
                        );

                    box-shadow:
                        0 0 50px
                        rgba(34,211,238,0.10);
                ">

                    <div style="
                        width:180px;
                        height:180px;

                        border-radius:50%;

                        display:flex;

                        flex-direction:column;

                        align-items:center;

                        justify-content:center;

                        background:
                            #08111f;

                        border:
                            1px solid
                            rgba(34,211,238,0.12);
                    ">

                        <div style="
                            color:#67e8f9;

                            font-size:38px;

                            font-weight:900;
                        ">
                            {confidence_percent:.1f}%
                        </div>

                        <div style="
                            margin-top:3px;

                            color:#64748b;

                            font-size:10px;

                            letter-spacing:1.5px;

                            font-weight:800;
                        ">
                            CERTAINTY
                        </div>

                    </div>

                </div>


                <div style="
                    text-align:center;

                    color:#475569;

                    font-size:11px;
                ">
                    Probability returned by XGBoost
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # DECISION CENTER
    # ========================================================

    with analytics_right:

        if prediction == 1:

            decision_title = "PASS"

            decision_text = (
                "The product appears to satisfy "
                "the learned quality patterns."
            )

            decision_icon = "✓"

            decision_color = "#6ee7b7"

            decision_bg = (
                "rgba(52,211,153,0.08)"
            )

        else:

            decision_title = "REVIEW"

            decision_text = (
                "The product contains visual patterns "
                "that require quality inspection."
            )

            decision_icon = "!"

            decision_color = "#fca5a5"

            decision_bg = (
                "rgba(239,68,68,0.08)"
            )


        st.markdown(
            f"""
            <div style="
                min-height:350px;

                padding:30px;

                border-radius:28px;

                background:
                    linear-gradient(
                        145deg,
                        {decision_bg},
                        rgba(15,23,42,0.70)
                    );

                border:
                    1px solid
                    {decision_color}30;

                position:relative;

                overflow:hidden;
            ">

                <div style="
                    color:#94a3b8;

                    font-size:11px;

                    font-weight:900;

                    letter-spacing:2px;
                ">
                    AI DECISION
                </div>


                <div style="
                    margin-top:35px;

                    width:82px;
                    height:82px;

                    border-radius:27px;

                    display:flex;

                    align-items:center;

                    justify-content:center;

                    background:
                        {decision_bg};

                    border:
                        1px solid
                        {decision_color}55;

                    color:
                        {decision_color};

                    font-size:43px;

                    font-weight:900;

                    box-shadow:
                        0 0 35px
                        {decision_color}18;
                ">
                    {decision_icon}
                </div>


                <div style="
                    margin-top:25px;

                    color:
                        {decision_color};

                    font-size:34px;

                    font-weight:900;

                    letter-spacing:-1px;
                ">
                    {decision_title}
                </div>


                <div style="
                    margin-top:10px;

                    color:#94a3b8;

                    font-size:13px;

                    line-height:1.8;
                ">
                    {decision_text}
                </div>


                <div style="
                    position:absolute;

                    right:-50px;
                    bottom:-50px;

                    width:170px;
                    height:170px;

                    border-radius:50%;

                    border:
                        1px solid
                        {decision_color}15;
                "></div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # PROBABILITY DISTRIBUTION
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:35px;
            margin-bottom:18px;

            color:#f8fafc;

            font-size:19px;

            font-weight:900;
        ">
            📊 Probability Distribution
        </div>
        """,
        unsafe_allow_html=True
    )


    probability_col1, probability_col2 = st.columns(
        2,
        gap="large"
    )


    bad_probability = float(
        probabilities[0]
    ) * 100


    good_probability = float(
        probabilities[1]
    ) * 100


    # ========================================================
    # BAD PROBABILITY CARD
    # ========================================================

    with probability_col1:

        st.markdown(
            f"""
            <div style="
                padding:27px;

                border-radius:24px;

                background:
                    linear-gradient(
                        135deg,
                        rgba(239,68,68,0.06),
                        rgba(15,23,42,0.70)
                    );

                border:
                    1px solid
                    rgba(248,113,113,0.12);
            ">

                <div style="
                    display:flex;

                    justify-content:space-between;

                    align-items:center;
                ">

                    <div style="
                        color:#fca5a5;

                        font-size:13px;

                        font-weight:900;

                        letter-spacing:1px;
                    ">
                        DEFECTIVE
                    </div>

                    <div style="
                        color:#fca5a5;

                        font-size:25px;

                        font-weight:900;
                    ">
                        {bad_probability:.2f}%
                    </div>

                </div>


                <div style="
                    margin-top:20px;

                    height:10px;

                    border-radius:20px;

                    background:
                        rgba(51,65,85,0.50);

                    overflow:hidden;
                ">

                    <div style="
                        width:{bad_probability}%;

                        height:100%;

                        border-radius:20px;

                        background:
                            linear-gradient(
                                90deg,
                                #ef4444,
                                #fb7185
                            );

                        box-shadow:
                            0 0 16px
                            rgba(239,68,68,0.30);
                    "></div>

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # GOOD PROBABILITY CARD
    # ========================================================

    with probability_col2:

        st.markdown(
            f"""
            <div style="
                padding:27px;

                border-radius:24px;

                background:
                    linear-gradient(
                        135deg,
                        rgba(52,211,153,0.06),
                        rgba(15,23,42,0.70)
                    );

                border:
                    1px solid
                    rgba(52,211,153,0.12);
            ">

                <div style="
                    display:flex;

                    justify-content:space-between;

                    align-items:center;
                ">

                    <div style="
                        color:#6ee7b7;

                        font-size:13px;

                        font-weight:900;

                        letter-spacing:1px;
                    ">
                        QUALITY PASSED
                    </div>

                    <div style="
                        color:#6ee7b7;

                        font-size:25px;

                        font-weight:900;
                    ">
                        {good_probability:.2f}%
                    </div>

                </div>


                <div style="
                    margin-top:20px;

                    height:10px;

                    border-radius:20px;

                    background:
                        rgba(51,65,85,0.50);

                    overflow:hidden;
                ">

                    <div style="
                        width:{good_probability}%;

                        height:100%;

                        border-radius:20px;

                        background:
                            linear-gradient(
                                90deg,
                                #10b981,
                                #34d399
                            );

                        box-shadow:
                            0 0 16px
                            rgba(52,211,153,0.30);
                    "></div>

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # FEATURE VECTOR INFORMATION
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:40px;
            margin-bottom:18px;

            color:#f8fafc;

            font-size:19px;

            font-weight:900;
        ">
            🧬 Vision Feature Signature
        </div>
        """,
        unsafe_allow_html=True
    )


    feature_count = (
        extracted_features.shape[1]
    )


    feature_mean = float(
        np.mean(
            extracted_features
        )
    )


    feature_std = float(
        np.std(
            extracted_features
        )
    )


    feature_min = float(
        np.min(
            extracted_features
        )
    )


    feature_max = float(
        np.max(
            extracted_features
        )
    )


    f1, f2, f3, f4 = st.columns(
        4
    )


    with f1:

        st.metric(
            "Feature Count",
            feature_count
        )


    with f2:

        st.metric(
            "Mean",
            f"{feature_mean:.4f}"
        )


    with f3:

        st.metric(
            "Std",
            f"{feature_std:.4f}"
        )


    with f4:

        st.metric(
            "Range",
            f"{feature_min:.2f} → {feature_max:.2f}"
        )


    # ========================================================
    # PREDICTION HISTORY
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:45px;
            margin-bottom:18px;

            color:#f8fafc;

            font-size:20px;

            font-weight:900;
        ">
            🛰 Inspection History
        </div>
        """,
        unsafe_allow_html=True
    )


    history = st.session_state[
        "prediction_history"
    ]


    if len(history) > 0:

        for index, item in enumerate(
            reversed(history[-8:])
        ):

            if item["prediction"] == "GOOD":

                icon = "✓"

                status_color = "#6ee7b7"

                status_text = "PASSED"

            else:

                icon = "!"

                status_color = "#fca5a5"

                status_text = "REVIEW"


            st.markdown(
                f"""
                <div style="
                    margin-bottom:10px;

                    padding:16px 20px;

                    border-radius:17px;

                    background:
                        rgba(15,23,42,0.58);

                    border:
                        1px solid
                        rgba(148,163,184,0.07);

                    display:flex;

                    align-items:center;

                    justify-content:space-between;
                ">

                    <div style="
                        display:flex;

                        align-items:center;

                        gap:14px;
                    ">

                        <div style="
                            width:36px;
                            height:36px;

                            border-radius:12px;

                            display:flex;

                            align-items:center;

                            justify-content:center;

                            background:
                                {status_color}12;

                            border:
                                1px solid
                                {status_color}30;

                            color:
                                {status_color};

                            font-weight:900;
                        ">
                            {icon}
                        </div>


                        <div>

                            <div style="
                                color:#cbd5e1;

                                font-size:12px;

                                font-weight:700;
                            ">
                                {item["name"]}
                            </div>

                            <div style="
                                margin-top:4px;

                                color:#475569;

                                font-size:10px;
                            ">
                                Inspection #{len(history) - index}
                            </div>

                        </div>

                    </div>


                    <div style="
                        text-align:right;
                    ">

                        <div style="
                            color:{status_color};

                            font-size:12px;

                            font-weight:900;
                        ">
                            {status_text}
                        </div>

                        <div style="
                            margin-top:4px;

                            color:#64748b;

                            font-size:10px;
                        ">
                            {item["confidence"] * 100:.1f}% confidence
                        </div>

                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )


    # ========================================================
    # CONTROL CENTER
    # ========================================================

    st.markdown(
        """
        <div style="
            margin-top:45px;
            margin-bottom:18px;

            color:#f8fafc;

            font-size:20px;

            font-weight:900;
        ">
            ⚙ Control Center
        </div>
        """,
        unsafe_allow_html=True
    )


    reset_col1, reset_col2 = st.columns(
        2,
        gap="large"
    )


    # ========================================================
    # NEW INSPECTION
    # ========================================================

    with reset_col1:

        if st.button(
            "↻  NEW INSPECTION",
            use_container_width=True
        ):

            st.session_state[
                "analysis_complete"
            ] = False

            st.session_state[
                "inspection_started"
            ] = False

            st.session_state.pop(
                "prediction",
                None
            )

            st.session_state.pop(
                "probabilities",
                None
            )

            st.session_state.pop(
                "confidence",
                None
            )

            st.session_state.pop(
                "features",
                None
            )

            st.session_state.pop(
                "result_info",
                None
            )

            st.rerun()


    # ========================================================
    # CLEAR HISTORY
    # ========================================================

    with reset_col2:

        if st.button(
            "⌫  CLEAR HISTORY",
            use_container_width=True
        ):

            st.session_state[
                "prediction_history"
            ] = []

            st.rerun()


# ============================================================
# EMPTY DASHBOARD STATE
# ============================================================

else:

    st.markdown(
        """
        <div style="
            margin-top:25px;

            padding:55px 30px;

            border-radius:28px;

            text-align:center;

            background:
                linear-gradient(
                    145deg,
                    rgba(15,23,42,0.65),
                    rgba(8,47,73,0.25)
                );

            border:
                1px dashed
                rgba(34,211,238,0.15);
        ">

            <div style="
                font-size:48px;

                opacity:0.75;
            ">
                ◌
            </div>


            <div style="
                margin-top:15px;

                color:#94a3b8;

                font-size:17px;

                font-weight:800;
            ">
                Dashboard Awaiting Analysis
            </div>


            <div style="
                margin-top:8px;

                color:#475569;

                font-size:12px;
            ">
                Upload an image and start an AI inspection
                to populate the intelligence center.
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PART 4 FOOTER
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:75px;
        padding:22px;

        text-align:center;

        border-top:
            1px solid
            rgba(148,163,184,0.06);

        color:#334155;

        font-size:10px;

        letter-spacing:3px;

        font-weight:700;
    ">
        EXPLORE PHOTO AI
        •
        INTELLIGENCE CENTER
        •
        PART 04
    </div>
    """,
    unsafe_allow_html=True
)
# ============================================================
# 🚀 EXPLORE PHOTO AI
# PART 5 / 5
# PROJECT ARCHITECTURE + FINAL EXPERIENCE
# ============================================================


# ============================================================
# FINAL EXPERIENCE SECTION
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:80px;
        margin-bottom:35px;
        position:relative;
    ">

        <div style="
            display:inline-flex;
            align-items:center;
            gap:9px;

            padding:8px 15px;

            border-radius:100px;

            background:
                rgba(34,211,238,0.06);

            border:
                1px solid
                rgba(34,211,238,0.15);

            color:#67e8f9;

            font-size:10px;

            font-weight:900;

            letter-spacing:2px;
        ">

            ◈ SYSTEM INTELLIGENCE

        </div>


        <div style="
            margin-top:16px;

            color:#f8fafc;

            font-size:32px;

            font-weight:900;

            letter-spacing:-1.3px;
        ">

            Behind The
            <span style="
                color:#22d3ee;
            ">
                Intelligence
            </span>

        </div>


        <div style="
            margin-top:9px;

            color:#64748b;

            font-size:13px;

            line-height:1.8;
        ">

            Explore how computer vision features and machine
            learning work together to inspect product quality.

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# AI PIPELINE ARCHITECTURE
# ============================================================

st.markdown(
    """
    <div style="
        padding:35px 25px;

        border-radius:30px;

        background:
            radial-gradient(
                circle at 15% 50%,
                rgba(34,211,238,0.08),
                transparent 30%
            ),

            radial-gradient(
                circle at 85% 50%,
                rgba(139,92,246,0.08),
                transparent 30%
            ),

            rgba(15,23,42,0.65);

        border:
            1px solid
            rgba(148,163,184,0.08);

        overflow:hidden;
    ">

        <div style="
            text-align:center;

            color:#94a3b8;

            font-size:10px;

            font-weight:900;

            letter-spacing:2px;

            margin-bottom:30px;
        ">
            HYBRID AI PIPELINE
        </div>


        <div style="
            display:flex;

            align-items:center;

            justify-content:center;

            gap:12px;

            flex-wrap:wrap;
        ">


            <!-- STEP 1 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(34,211,238,0.06);

                border:
                    1px solid
                    rgba(34,211,238,0.14);
            ">

                <div style="
                    font-size:29px;
                ">
                    🖼️
                </div>

                <div style="
                    margin-top:10px;

                    color:#67e8f9;

                    font-size:12px;

                    font-weight:900;
                ">
                    IMAGE
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    User Upload
                </div>

            </div>


            <div style="
                color:#334155;

                font-size:22px;
            ">
                →
            </div>


            <!-- STEP 2 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(96,165,250,0.06);

                border:
                    1px solid
                    rgba(96,165,250,0.14);
            ">

                <div style="
                    font-size:29px;
                ">
                    ⚙️
                </div>

                <div style="
                    margin-top:10px;

                    color:#93c5fd;

                    font-size:12px;

                    font-weight:900;
                ">
                    PREPROCESS
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    Resize • Normalize
                </div>

            </div>


            <div style="
                color:#334155;

                font-size:22px;
            ">
                →
            </div>


            <!-- STEP 3 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(139,92,246,0.07);

                border:
                    1px solid
                    rgba(139,92,246,0.15);
            ">

                <div style="
                    font-size:29px;
                ">
                    🧠
                </div>

                <div style="
                    margin-top:10px;

                    color:#c4b5fd;

                    font-size:12px;

                    font-weight:900;
                ">
                    MOBILENETV2
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    Feature Extraction
                </div>

            </div>


            <div style="
                color:#334155;

                font-size:22px;
            ">
                →
            </div>


            <!-- STEP 4 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(251,191,36,0.06);

                border:
                    1px solid
                    rgba(251,191,36,0.14);
            ">

                <div style="
                    font-size:29px;
                ">
                    📐
                </div>

                <div style="
                    margin-top:10px;

                    color:#fcd34d;

                    font-size:12px;

                    font-weight:900;
                ">
                    1280 FEATURES
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    Vision Signature
                </div>

            </div>


            <div style="
                color:#334155;

                font-size:22px;
            ">
                →
            </div>


            <!-- STEP 5 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(52,211,153,0.06);

                border:
                    1px solid
                    rgba(52,211,153,0.14);
            ">

                <div style="
                    font-size:29px;
                ">
                    🌲
                </div>

                <div style="
                    margin-top:10px;

                    color:#6ee7b7;

                    font-size:12px;

                    font-weight:900;
                ">
                    XGBOOST
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    Classification
                </div>

            </div>


            <div style="
                color:#334155;

                font-size:22px;
            ">
                →
            </div>


            <!-- STEP 6 -->

            <div style="
                width:145px;

                padding:22px 15px;

                text-align:center;

                border-radius:20px;

                background:
                    rgba(244,114,182,0.06);

                border:
                    1px solid
                    rgba(244,114,182,0.14);
            ">

                <div style="
                    font-size:29px;
                ">
                    🎯
                </div>

                <div style="
                    margin-top:10px;

                    color:#f9a8d4;

                    font-size:12px;

                    font-weight:900;
                ">
                    DECISION
                </div>

                <div style="
                    margin-top:5px;

                    color:#475569;

                    font-size:9px;
                ">
                    Good / Defective
                </div>

            </div>

        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TECHNOLOGY STACK
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:45px;
        margin-bottom:20px;

        color:#f8fafc;

        font-size:21px;

        font-weight:900;
    ">
        ⚡ Technology Stack
    </div>
    """,
    unsafe_allow_html=True
)


tech1, tech2, tech3, tech4 = st.columns(
    4,
    gap="medium"
)


with tech1:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(34,211,238,0.045);

            border:
                1px solid
                rgba(34,211,238,0.10);
        ">

            <div style="
                font-size:28px;
            ">
                🐍
            </div>

            <div style="
                margin-top:12px;

                color:#e2e8f0;

                font-weight:900;

                font-size:13px;
            ">
                Python
            </div>

            <div style="
                margin-top:6px;

                color:#475569;

                font-size:10px;
            ">
                Core Programming
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with tech2:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(139,92,246,0.045);

            border:
                1px solid
                rgba(139,92,246,0.10);
        ">

            <div style="
                font-size:28px;
            ">
                👁️
            </div>

            <div style="
                margin-top:12px;

                color:#e2e8f0;

                font-weight:900;

                font-size:13px;
            ">
                Computer Vision
            </div>

            <div style="
                margin-top:6px;

                color:#475569;

                font-size:10px;
            ">
                Image Intelligence
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with tech3:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(52,211,153,0.045);

            border:
                1px solid
                rgba(52,211,153,0.10);
        ">

            <div style="
                font-size:28px;
            ">
                🌲
            </div>

            <div style="
                margin-top:12px;

                color:#e2e8f0;

                font-weight:900;

                font-size:13px;
            ">
                XGBoost
            </div>

            <div style="
                margin-top:6px;

                color:#475569;

                font-size:10px;
            ">
                ML Classification
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with tech4:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(251,191,36,0.045);

            border:
                1px solid
                rgba(251,191,36,0.10);
        ">

            <div style="
                font-size:28px;
            ">
                🚀
            </div>

            <div style="
                margin-top:12px;

                color:#e2e8f0;

                font-weight:900;

                font-size:13px;
            ">
                Streamlit
            </div>

            <div style="
                margin-top:6px;

                color:#475569;

                font-size:10px;
            ">
                AI Deployment
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:45px;
        margin-bottom:20px;

        color:#f8fafc;

        font-size:21px;

        font-weight:900;
    ">
        🧠 AI Model Information
    </div>
    """,
    unsafe_allow_html=True
)


model_col1, model_col2 = st.columns(
    2,
    gap="large"
)


with model_col1:

    st.markdown(
        """
        <div style="
            padding:28px;

            border-radius:26px;

            background:
                linear-gradient(
                    145deg,
                    rgba(139,92,246,0.07),
                    rgba(15,23,42,0.70)
                );

            border:
                1px solid
                rgba(139,92,246,0.12);
        ">

            <div style="
                color:#c4b5fd;

                font-size:11px;

                font-weight:900;

                letter-spacing:2px;
            ">
                FEATURE EXTRACTOR
            </div>


            <div style="
                margin-top:14px;

                color:#f8fafc;

                font-size:25px;

                font-weight:900;
            ">
                MobileNetV2
            </div>


            <div style="
                margin-top:10px;

                color:#64748b;

                font-size:12px;

                line-height:1.8;
            ">
                Lightweight convolutional neural network used
                to transform visual information into a compact
                numerical representation.
            </div>


            <div style="
                margin-top:22px;

                padding:13px 15px;

                border-radius:14px;

                background:
                    rgba(139,92,246,0.06);

                color:#a78bfa;

                font-size:11px;

                font-weight:800;
            ">
                OUTPUT → 1280-D FEATURE VECTOR
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with model_col2:

    st.markdown(
        """
        <div style="
            padding:28px;

            border-radius:26px;

            background:
                linear-gradient(
                    145deg,
                    rgba(52,211,153,0.07),
                    rgba(15,23,42,0.70)
                );

            border:
                1px solid
                rgba(52,211,153,0.12);
        ">

            <div style="
                color:#6ee7b7;

                font-size:11px;

                font-weight:900;

                letter-spacing:2px;
            ">
                CLASSIFIER
            </div>


            <div style="
                margin-top:14px;

                color:#f8fafc;

                font-size:25px;

                font-weight:900;
            ">
                XGBoost
            </div>


            <div style="
                margin-top:10px;

                color:#64748b;

                font-size:12px;

                line-height:1.8;
            ">
                Gradient boosting classifier trained on visual
                feature representations to identify whether
                the inspected product is good or defective.
            </div>


            <div style="
                margin-top:22px;

                padding:13px 15px;

                border-radius:14px;

                background:
                    rgba(52,211,153,0.06);

                color:#6ee7b7;

                font-size:11px;

                font-weight:800;
            ">
                OUTPUT → QUALITY CLASS
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:45px;
        margin-bottom:20px;

        color:#f8fafc;

        font-size:21px;

        font-weight:900;
    ">
        🗃️ Dataset Intelligence
    </div>
    """,
    unsafe_allow_html=True
)


dataset_card1, dataset_card2, dataset_card3 = st.columns(
    3,
    gap="medium"
)


with dataset_card1:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(15,23,42,0.65);

            border:
                1px solid
                rgba(148,163,184,0.08);

            text-align:center;
        ">

            <div style="
                font-size:27px;
            ">
                🖼️
            </div>

            <div style="
                margin-top:12px;

                color:#67e8f9;

                font-size:25px;

                font-weight:900;
            ">
                34K+
            </div>

            <div style="
                margin-top:5px;

                color:#64748b;

                font-size:10px;

                font-weight:800;
            ">
                ORIGINAL IMAGES
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with dataset_card2:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(15,23,42,0.65);

            border:
                1px solid
                rgba(148,163,184,0.08);

            text-align:center;
        ">

            <div style="
                font-size:27px;
            ">
                🧪
            </div>

            <div style="
                margin-top:12px;

                color:#c4b5fd;

                font-size:25px;

                font-weight:900;
            ">
                2
            </div>

            <div style="
                margin-top:5px;

                color:#64748b;

                font-size:10px;

                font-weight:800;
            ">
                QUALITY CLASSES
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


with dataset_card3:

    st.markdown(
        """
        <div style="
            padding:25px;

            border-radius:22px;

            background:
                rgba(15,23,42,0.65);

            border:
                1px solid
                rgba(148,163,184,0.08);

            text-align:center;
        ">

            <div style="
                font-size:27px;
            ">
                🎯
            </div>

            <div style="
                margin-top:12px;

                color:#6ee7b7;

                font-size:25px;

                font-weight:900;
            ">
                93%+
            </div>

            <div style="
                margin-top:5px;

                color:#64748b;

                font-size:10px;

                font-weight:800;
            ">
                BEST TEST ACCURACY
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# INSPECTION REPORT
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:50px;
        margin-bottom:20px;

        color:#f8fafc;

        font-size:21px;

        font-weight:900;
    ">
        📄 Inspection Report
    </div>
    """,
    unsafe_allow_html=True
)


if st.session_state.get(
    "analysis_complete",
    False
):

    report_prediction = (
        "GOOD"
        if prediction == 1
        else "DEFECTIVE"
    )


    report_confidence = (
        confidence * 100
    )


    report_text = f"""
EXPLORE PHOTO AI
AI QUALITY INSPECTION REPORT
==========================================

Inspection Result
-----------------
Prediction: {report_prediction}
Confidence: {report_confidence:.2f}%

Probability Distribution
------------------------
Defective: {bad_probability:.2f}%
Good: {good_probability:.2f}%

AI Architecture
---------------
Image
   ↓
Preprocessing
   ↓
MobileNetV2
   ↓
1280 Feature Vector
   ↓
XGBoost
   ↓
Quality Classification

Vision Features
---------------
Feature Count: {feature_count}
Mean: {feature_mean:.6f}
Standard Deviation: {feature_std:.6f}
Minimum: {feature_min:.6f}
Maximum: {feature_max:.6f}

Machine Learning Model
----------------------
Feature Extractor: MobileNetV2
Classifier: XGBoost

Deployment
----------
Streamlit
ONNX Runtime

==========================================
Developed By
ENG. AMR MAHMOUD
MECHATRONICS ENGINEER

Explore Photo AI
AI Product Quality Inspection System
==========================================
"""


    st.download_button(
        label="⬇  DOWNLOAD AI INSPECTION REPORT",
        data=report_text,
        file_name="AI_Inspection_Report.txt",
        mime="text/plain",
        use_container_width=True
    )


else:

    st.info(
        "Run an inspection first to generate a report."
    )


# ============================================================
# FINAL SYSTEM STATUS
# ============================================================

st.markdown(
    """
    <div style="
        margin-top:55px;

        padding:25px;

        border-radius:24px;

        background:
            linear-gradient(
                90deg,
                rgba(34,211,238,0.045),
                rgba(139,92,246,0.045)
            );

        border:
            1px solid
            rgba(148,163,184,0.07);

        text-align:center;
    ">

        <div style="
            color:#22d3ee;

            font-size:10px;

            font-weight:900;

            letter-spacing:3px;
        ">
            SYSTEM STATUS
        </div>


        <div style="
            margin-top:12px;

            color:#cbd5e1;

            font-size:13px;

            font-weight:800;
        ">
            ● AI PIPELINE ONLINE
        </div>


        <div style="
            margin-top:7px;

            color:#475569;

            font-size:10px;
        ">
            ONNX Vision Engine • XGBoost Classifier • Streamlit Interface
        </div>

    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MASSIVE FINAL FOOTER
# ============================================================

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

<div class="footerText">

❤️ Crafted with Passion & Innovation ❤️

<br><br>

© 2026 EXPLORE PHOTO AI

</div>

</div>

""", unsafe_allow_html=True)


# ============================================================
# END OF APPLICATION
# ============================================================

st.markdown(
    """
    <style>

    /* ======================================================
       FINAL MICRO ANIMATIONS
       ====================================================== */

    @keyframes exploreGlow {

        0% {
            opacity:0.65;
            transform:scale(1);
        }

        50% {
            opacity:1;
            transform:scale(1.015);
        }

        100% {
            opacity:0.65;
            transform:scale(1);
        }

    }


    @keyframes exploreFloat {

        0% {
            transform:translateY(0px);
        }

        50% {
            transform:translateY(-5px);
        }

        100% {
            transform:translateY(0px);
        }

    }


    /* subtle glass effect */

    [data-testid="stMetric"] {

        background:
            rgba(15,23,42,0.45);

        border-radius:18px;

        padding:12px;

        border:
            1px solid
            rgba(148,163,184,0.05);
    }


    /* buttons */

    .stDownloadButton button {

        min-height:52px !important;

        border-radius:16px !important;

        border:
            1px solid
            rgba(34,211,238,0.18) !important;

        background:
            linear-gradient(
                135deg,
                rgba(34,211,238,0.08),
                rgba(139,92,246,0.08)
            ) !important;

        color:#67e8f9 !important;

        font-weight:900 !important;

        letter-spacing:0.8px !important;

        transition:
            all 0.3s ease !important;
    }


    .stDownloadButton button:hover {

        transform:
            translateY(-2px);

        box-shadow:
            0 12px 35px
            rgba(34,211,238,0.12);
    }


    /* hide streamlit branding */

    #MainMenu {

        visibility:hidden;

    }


    footer {

        visibility:hidden;

    }



    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FINAL APPLICATION MARKER
# ============================================================

st.markdown(
    """
    <div style="
        text-align:center;

        margin-top:30px;

        margin-bottom:20px;

        color:#1e293b;

        font-size:8px;

        letter-spacing:3px;
    ">
        EXPLORE PHOTO AI • FINAL BUILD • 5/5
    </div>
    """,
    unsafe_allow_html=True
)