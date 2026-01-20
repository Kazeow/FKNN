import streamlit as st
import pandas as pd
import os
from datetime import datetime

st.set_page_config(page_title="Klasifikasi Hipertensi", layout="wide")



# ------------------- CLEAN CSS -------------------
clean_css = """
<style>
body {
    background: #064e3b;
}

.stApp {
    background: #064e3b !important;
}

/* Left section */
.left-box {
    padding: 20px;
    color: white;
}

/* Title */
.title-text {
    font-size: 48px;
    font-weight: 900;
    color: white;
    line-height: 1.1;
    margin-top: 20px;
    animation: fadeIn 0.5s ease;
}

/* Right form container */
.form-box {
    background: rgba(255,255,255,0.07);
    padding: 30px;
    border-radius: 18px;
    backdrop-filter: blur(8px);
    animation: fadeIn 0.6s ease;
}

/* Inputs */
.stTextInput > div > div > input,
.stNumberInput > div > input {
    border-radius: 12px !important;
    background: #1f2937 !important;
    color: white !important;
}

/* Glowing button */
button[kind="secondary"] {
    background: #10b981 !important;
    padding: 12px 26px;
    border-radius: 12px;
    color: white !important;
    font-weight: bold;
    border: none;
    box-shadow: 0 0 12px #10b981;
    transition: 0.2s;
}

button[kind="secondary"]:hover {
    background: #0fa971 !important;
    box-shadow: 0 0 20px #10b981;
}

/* Result color classes */
.result-normal {
    background: #bbf7d0;   /* soft green */
    color: #065f46;
}

.result-pra {
    background: #fef9c3;   /* soft yellow */
    color: #854d0e;
}

.result-hip {
    background: #fecaca;   /* soft red */
    color: #7f1d1d;
}

/* Result box */
.pred-box {
    padding: 22px;
    border-radius: 15px;
    font-size: 20px;
    font-weight: 700;
    animation: fadeIn 0.8s ease;
}

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Mobile responsive */
@media (max-width: 768px) {
    .title-text {
        font-size: 36px;
    }
}
</style>
"""
st.markdown(clean_css, unsafe_allow_html=True)

col1, col2 = st.columns([1.1, 1.6])

with col1:
    st.image("logo.png", width=120)
    st.markdown("<div class='title-text'>KLASIFIKASI<br>HIPERTENSI</div>", unsafe_allow_html=True)

with col2:
    nama = st.text_input("Nama")
    tds = st.number_input("Tekanan Darah Sistolik", min_value=50, max_value=250, value=120)
    tdd = st.number_input("Tekanan Darah Diastolik", min_value=30, max_value=150, value=80)

    tombol = st.button("PREDIKSI")

    if tombol:
        if tds < 120 and tdd < 80:
            hasil = "Normal"
            warna = "result-normal"
        elif 120 <= tds <= 139 or 80 <= tdd <= 89:
            hasil = "Pra-Hipertensi"
            warna = "result-pra"
        else:
            hasil = "Hipertensi"
            warna = "result-hip"

        st.markdown(
            f"<div class='pred-box {warna}'>Hasil: {nama} tergolong {hasil}</div>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    
