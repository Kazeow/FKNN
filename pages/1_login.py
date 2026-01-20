import streamlit as st

st.set_page_config(page_title="Login Admin")
# ================= CONFIG =================
st.set_page_config(
    page_title="Login Sistem FKNN",
    layout="centered"
)

# ================= STYLE =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #064e3b, #022c22);
}

.login-box {
    background: rgba(255,255,255,0.08);
    padding: 40px;
    border-radius: 20px;
    box-shadow: 0 0 25px rgba(16,185,129,0.35);
    backdrop-filter: blur(10px);
}

.login-title {
    font-size: 38px;
    font-weight: 900;
    color: white;
    text-align: center;
    margin-bottom: 5px;
}

.login-sub {
    text-align: center;
    color: #d1fae5;
    margin-bottom: 30px;
}

.stTextInput input {
    background: #1f2937 !important;
    color: white !important;
    border-radius: 12px !important;
}

.stButton button {
    width: 100%;
    background: #10b981;
    color: white;
    padding: 14px;
    border-radius: 14px;
    font-weight: 700;
    box-shadow: 0 0 15px #10b981;
}
</style>
""", unsafe_allow_html=True)


#JIKA SUDAH LOGIN, LANGSUNG PINDAH
if st.session_state.get("is_logged_in"):
    st.switch_page("pages/admin.py")

st.title("Login Admin")

username = st.text_input("Username")
password = st.text_input("Password", type="password")

if st.button("Login"):
    if username == "admin" and password == "123":
        st.session_state.is_logged_in = True
        st.rerun()   
    else:
        st.error("Username atau password salah")
