import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

def file_kosong(file):
    return (not os.path.exists(file)) or os.path.getsize(file) == 0

# ================= CONFIG =================
st.set_page_config("FKNN Hipertensi", layout="wide")

if not st.session_state.get("is_logged_in"):
    st.switch_page("pages/1_login.py")

# ================= FILE =================
DATA_LATIH = "data_latih.csv"
TETANGGA = "hasil_tetangga.csv"
KEANGGOTAAN = "hasil_keanggotaan_kelas.csv"
RINGKASAN = "hasil_ringkasan.csv"

# ================= CSV =================
def init_csv(file, cols):
    if not os.path.exists(file):
        pd.DataFrame(columns=cols).to_csv(file, index=False)

init_csv(DATA_LATIH, ["nama","tds","tdd","kelas"])
init_csv(TETANGGA, ["nama_uji","tetangga_ke","nama_latih","kelas","jarak"])
init_csv(KEANGGOTAAN, ["nama_uji","kelas","nilai_keanggotaan"])
init_csv(RINGKASAN, ["nama_uji","tds","tdd","k","m","kelas"])

# ================= FKNN =================
def fuzzy_membership_latih(kelas, kelas_list):
    return {k: 1.0 if k == kelas else 0.0 for k in kelas_list}

def fknn_predict(df, data_uji, k, m):
    fitur = ["tds","tdd"]
    kelas_list = df["kelas"].unique().tolist()

    norm = df.copy()
    for f in fitur:
        if df[f].max() != df[f].min():
            norm[f] = (df[f]-df[f].min())/(df[f].max()-df[f].min())
        else:
            norm[f] = 0

    uji = {
        f:(data_uji[f]-df[f].min())/(df[f].max()-df[f].min())
        for f in fitur
    }

    norm["jarak"] = np.sqrt(
        (norm["tds"]-uji["tds"])**2 +
        (norm["tdd"]-uji["tdd"])**2
    )

    tetangga = norm.sort_values("jarak").head(k).reset_index(drop=True)

    mu_uji = {kls:0.0 for kls in kelas_list}
    bobot_total = 0

    for _, r in tetangga.iterrows():
        d = r["jarak"] if r["jarak"] != 0 else 1e-6
        w = 1/(d**(2/(m-1)))
        bobot_total += w
        mu_latih = fuzzy_membership_latih(r["kelas"], kelas_list)
        for kls in kelas_list:
            mu_uji[kls] += mu_latih[kls]*w

    for kls in mu_uji:
        mu_uji[kls] /= bobot_total

    hasil = max(mu_uji, key=mu_uji.get)
    return hasil, tetangga, mu_uji

# ================= CSS =================
st.markdown("""
<style>
.stApp { background-color: #064e3b; }
h1,h2,h3,h4,label,p,div { color: white; }
.stDataFrame { background: white; border-radius: 8px; padding: 10px; }
.stButton button {
    background-color:#10b981 !important;
    color:white !important;
    border-radius:5px;
}
</style>
""", unsafe_allow_html=True)

# ================= UI =================
st.title("Sistem Klasifikasi Penyakit Hipertensi Berbasis FKNN")
menu = st.sidebar.radio("Menu", [
    "Data Latih",
    "Eksplorasi Data (EDA)",
    "Normalisasi Data",
    "Perhitungan FKNN",
    "Evaluasi Model"
])
# ================= DATA LATIH CRUD =================
if menu == "Data Latih":
    df = pd.read_csv(DATA_LATIH)

    # --- TAMBAH DATA MANUAL ---
    st.subheader("Tambah Data")
    c1, c2, c3, c4 = st.columns(4)
    with c1: nama = st.text_input("Nama")
    with c2: tds = st.number_input("TDS (mmHg)", 50, 300)
    with c3: tdd = st.number_input("TDD (mmHg)", 30, 200)
    with c4: kelas = st.selectbox("Kelas", ["Normal", "Prehipertensi", "Hipertensi"])

    if st.button("Tambah Data"):
        if nama.strip() != "":
            df = pd.concat([df, pd.DataFrame([{
                "nama": nama,
                "tds": tds,
                "tdd": tdd,
                "kelas": kelas
            }])], ignore_index=True)
            df.to_csv(DATA_LATIH, index=False)
            st.success("Data berhasil ditambahkan.")
            st.rerun()
        else:
            st.warning("Nama tidak boleh kosong.")

    # --- UPLOAD FILE CSV/EXCEL ---
    st.divider()
    st.subheader("Upload File")

    uploaded_file = st.file_uploader(
        "Unggah file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:
        try:
            # deteksi format
            if uploaded_file.name.endswith(".csv"):
                df_upload = pd.read_csv(uploaded_file)
            else:
                df_upload = pd.read_excel(uploaded_file)

            # validasi kolom
            required_cols = {"nama", "tds", "tdd", "kelas"}
            if not required_cols.issubset(df_upload.columns):
                st.error("File harus memiliki kolom: nama, tds, tdd, kelas.")
            else:
                # GANTI seluruh data lama
                df = df_upload.copy()
                df.to_csv(DATA_LATIH, index=False)
                st.success(f"✅ {len(df)} data berhasil diunggah dan disimpan.")
                st.rerun()  # tampilkan ulang tabel
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

    # --- EDIT & HAPUS DATA ---
    st.divider()
    st.subheader("Edit / Hapus Data")

    if not df.empty:
        index = st.selectbox("Pilih Index Data", df.index)
        nama_e = st.text_input("Nama", df.loc[index, "nama"])
        tds_e = st.number_input("TDS", 50, 300, int(df.loc[index, "tds"]))
        tdd_e = st.number_input("TDD", 30, 200, int(df.loc[index, "tdd"]))
        kelas_e = st.selectbox(
            "Kelas",
            ["Normal", "Prehipertensi", "Hipertensi"],
            index=["Normal", "Prehipertensi", "Hipertensi"].index(df.loc[index, "kelas"])
        )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Update"):
                df.loc[index] = [nama_e, tds_e, tdd_e, kelas_e]
                df.to_csv(DATA_LATIH, index=False)
                st.success("✅ Data diperbarui.")
                st.rerun()
        with c2:
            if st.button("Hapus"):
                df = df.drop(index).reset_index(drop=True)
                df.to_csv(DATA_LATIH, index=False)
                st.warning("🗑️ Data dihapus.")
                st.rerun()

    # --- TABEL DATA UTAMA ---
    st.divider()
    st.subheader("Data Latih")
    if df.empty:
        st.info("Belum ada data pasien.")
    else:
        st.dataframe(df, use_container_width=True)
        st.caption(f"Jumlah total data: {len(df)} pasien.")


# ================= EKSPLORASI DATA =================
elif menu == "Eksplorasi Data (EDA)":
    st.subheader("Exploratory Data Analysis (EDA)")
    df = pd.read_csv(DATA_LATIH)
    if df.empty:
        st.warning("Data latih kosong. Tambahkan data terlebih dahulu.")
        st.stop()

    st.write("### Statistik Deskriptif Tekanan Darah")
    st.dataframe(df[["tds","tdd"]].describe().T, use_container_width=True)

    st.write("### Distribusi Tekanan Darah (Histogram)")
    fig, ax = plt.subplots(1, 2, figsize=(12,5))
    sns.histplot(df["tds"], bins=15, kde=True, color="green", ax=ax[0])
    ax[0].set_title("Distribusi Tekanan Darah Sistolik (TDS)")
    sns.histplot(df["tdd"], bins=15, kde=True, color="teal", ax=ax[1])
    ax[1].set_title("Distribusi Tekanan Darah Diastolik (TDD)")
    st.pyplot(fig)

    st.write("### Visualisasi Boxplot")
    fig2, ax2 = plt.subplots(1, 2, figsize=(12,5))
    sns.boxplot(y=df["tds"], color="lightgreen", ax=ax2[0])
    ax2[0].set_title("Boxplot Tekanan Darah Sistolik")
    sns.boxplot(y=df["tdd"], color="lightseagreen", ax=ax2[1])
    ax2[1].set_title("Boxplot Tekanan Darah Diastolik")
    st.pyplot(fig2)
# ================= NORMALISASI DATA =================
elif menu == "Normalisasi Data":
    st.subheader("Normalisasi Data (Min–Max)")

    # 1️⃣ Baca data latih
    df = pd.read_csv(DATA_LATIH)
    if df.empty:
        st.warning("Data latih kosong. Silakan tambahkan data terlebih dahulu.")
        st.stop()
   
    # Tambahkan di bagian awal sebelum normalisasi
    df["kelas"] = df["kelas"].replace({
        "Hipertensi Derajat I": "Hipertensi",
        "Hipertensi Derajat II": "Hipertensi",
        "Hipertensi Derajat III": "Hipertensi"
    })


    # 2️⃣ Samakan nama kolom (antisipasi huruf besar/kecil)
    df.columns = [c.lower() for c in df.columns]

    # 3️⃣ Hitung jumlah awal
    total_awal = len(df)

    # 4️⃣ Hapus data ekstrem (outlier)
    #    Kriteria: TDS > 250 mmHg atau TDD < 60 mmHg
    df_bersih = df[(df["tds"] <= 250) & (df["tdd"] >= 60)].copy()

    total_akhir = len(df_bersih)
    data_terhapus = total_awal - total_akhir

    st.write(f"Jumlah data awal: **{total_awal}**")
    st.write(f"Jumlah data setelah pembersihan: **{total_akhir}**")
    st.write(f"Data dihapus karena outlier: **{data_terhapus}**")

    # 5️⃣ Normalisasi data bersih (Min–Max)
    df_norm = df_bersih.copy()
    for f in ["tds", "tdd"]:
        if df_norm[f].max() != df_norm[f].min():
            df_norm[f"{f}_norm"] = (df_norm[f] - df_norm[f].min()) / (df_norm[f].max() - df_norm[f].min())
        else:
            df_norm[f"{f}_norm"] = 0

            # 6️⃣ Simpan hasil normalisasi ke file baru
            output_file = "data_normalisasi.csv"
            df_norm.to_csv(output_file, index=False)

        # 7️⃣ Pastikan tidak menampilkan data lama
        st.subheader("Tabel Hasil Normalisasi Data Tekanan Darah")

        # Bersihkan cache tampilan Streamlit sebelum render ulang
        st.cache_data.clear()

        # Tampilkan hanya data hasil bersih
        st.dataframe(df_norm.reset_index(drop=True), use_container_width=True)

        # Tampilkan jumlah baris hasil filter
        st.caption(f"Menampilkan {len(df_norm)} data setelah pembersihan dan normalisasi.")


    # 8️⃣ Tombol untuk unduh hasil normalisasi
    csv_norm = df_norm.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Unduh Data Normalisasi",
        data=csv_norm,
        file_name="data_normalisasi.csv",
        mime="text/csv"
    )
# ================= PERHITUNGAN FKNN =================
elif menu == "Perhitungan FKNN":
    df = pd.read_csv(DATA_LATIH)
    if df.empty:
        st.warning("Data latih kosong")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1: nama_uji = st.text_input("Nama Pasien Uji")
    with c2: tds = st.number_input("TDS Uji", 50, 300)
    with c3: tdd = st.number_input("TDD Uji", 30, 200)
    with c4: k = st.number_input("K", 1, len(df), 5)

    m = st.number_input("m", value=2)

    if st.button("Hitung FKNN"):
        hasil, tetangga, mu = fknn_predict(df, {"tds": tds, "tdd": tdd}, k, m)

        # ================= SIMPAN HASIL =================
        tetangga_data = pd.DataFrame([
            {
                "nama_uji": nama_uji,
                "tetangga_ke": i + 1,
                "nama_latih": row["nama"],
                "kelas": row["kelas"],
                "jarak": row["jarak"]
            }
            for i, row in tetangga.iterrows()
        ])
        tetangga_data.to_csv(TETANGGA, mode="a", header=file_kosong(TETANGGA), index=False)

        mu_data = pd.DataFrame([
            {
                "nama_uji": nama_uji,
                "kelas": kls,
                "nilai_keanggotaan": val
            }
            for kls, val in mu.items()
        ])
        mu_data.to_csv(KEANGGOTAAN, mode="a", header=file_kosong(KEANGGOTAAN), index=False)

        ringkasan_data = pd.DataFrame([{
            "nama_uji": nama_uji,
            "tds": tds,
            "tdd": tdd,
            "k": k,
            "m": m,
            "kelas": hasil
        }])
        ringkasan_data.to_csv(RINGKASAN, mode="a", header=file_kosong(RINGKASAN), index=False)

        st.success(f"Hasil Klasifikasi: {hasil}")

        # ================= GRAFIK =================
        st.subheader("Nilai Keanggotaan Fuzzy per Kelas")
        mu_df = pd.DataFrame(list(mu.items()), columns=["Kelas", "Nilai Keanggotaan"])
        st.bar_chart(mu_df.set_index("Kelas"))

    # ================= RIWAYAT =================
    st.divider()

    st.subheader("Tabel Tetangga")
    if os.path.exists(TETANGGA) and os.path.getsize(TETANGGA) > 0:
        st.dataframe(pd.read_csv(TETANGGA), use_container_width=True)
    else:
        st.info("Belum ada data tetangga.")

    st.subheader("Tabel Keanggotaan")
    if os.path.exists(KEANGGOTAAN) and os.path.getsize(KEANGGOTAAN) > 0:
        st.dataframe(pd.read_csv(KEANGGOTAAN), use_container_width=True)
    else:
        st.info("Belum ada data keanggotaan.")

    st.subheader("Tabel Hasil")
    if os.path.exists(RINGKASAN) and os.path.getsize(RINGKASAN) > 0:
        st.dataframe(pd.read_csv(RINGKASAN), use_container_width=True)
    else:
        st.info("Belum ada hasil klasifikasi.")

# ================= EVALUASI MODEL =================
else:
    st.subheader("Evaluasi Kinerja Model FKNN")

    # ================= BACA DATA LATIH =================
    df = pd.read_csv(DATA_LATIH)
    if df.empty:
        st.warning("Data latih kosong. Tambahkan data terlebih dahulu di menu Data Latih.")
        st.stop()

    # ================= PILIH MODE =================
    mode = st.radio(
        "Pilih sumber data untuk evaluasi:",
        ["Gunakan Data Latih (LOOCV)", "Unggah Data Uji (CSV)"]
    )

    df_uji = None
    if mode == "Unggah Data Uji (CSV)":
        uploaded_file = st.file_uploader("Unggah file data_uji.csv", type=["csv"])
        if uploaded_file is not None:
            try:
                df_uji = pd.read_csv(uploaded_file)
            except pd.errors.ParserError:
                df_uji = pd.read_csv(uploaded_file, sep="\t")

            st.success("✅ Data uji berhasil dimuat.")
            st.dataframe(df_uji, use_container_width=True)
        else:
            st.info("Unggah file CSV dengan kolom tds, tdd, dan (opsional) kelas.")
            st.stop()

    # ================= TOMBOL EKSEKUSI =================
    if st.button("Hitung Evaluasi Model"):
        y_true, y_pred = [], []
        k, m = 3, 2  # parameter FKNN

        # ================= MODE LOOCV =================
        if mode == "Gunakan Data Latih (LOOCV)":
            kelas_prediksi = []

            for i in range(len(df)):
                df_latih = df.drop(i).reset_index(drop=True)

                data_uji = {
                    "tds": df.loc[i, "tds"],
                    "tdd": df.loc[i, "tdd"]
                }

                hasil, _, _ = fknn_predict(df_latih, data_uji, k, m)

                kelas_prediksi.append(hasil)
                y_true.append(df.loc[i, "kelas"])
                y_pred.append(hasil)

            df_hasil = df.copy()
            df_hasil["kelas_prediksi"] = kelas_prediksi
            df_hasil["status_prediksi"] = (
                df_hasil["kelas"] == df_hasil["kelas_prediksi"]
            )

            st.subheader("Tabel Data Latih dengan Hasil Prediksi (LOOCV)")
            st.dataframe(df_hasil, use_container_width=True)

            # ===== AKURASI BERDASARKAN STATUS =====
            total_data = len(df_hasil)
            benar = df_hasil["status_prediksi"].sum()
            salah = total_data - benar
            akurasi = (benar / total_data) * 100

        # ================= MODE DATA UJI =================
        else:
            kelas_prediksi = []

            for _, row in df_uji.iterrows():
                data_uji = {
                    "tds": row["tds"],
                    "tdd": row["tdd"]
                }

                hasil, _, _ = fknn_predict(df, data_uji, k, m)
                kelas_prediksi.append(hasil)
                y_pred.append(hasil)

                if "kelas" in df_uji.columns:
                    y_true.append(row["kelas"])

            df_uji["kelas_prediksi"] = kelas_prediksi

            if "kelas" in df_uji.columns:
                df_uji["status_prediksi"] = (
                    df_uji["kelas"] == df_uji["kelas_prediksi"]
                )

                total_data = len(df_uji)
                benar = df_uji["status_prediksi"].sum()
                salah = total_data - benar
                akurasi = (benar / total_data) * 100
            else:
                st.subheader("Tabel Data Uji dengan Hasil Prediksi")
                st.dataframe(df_uji, use_container_width=True)
                st.info("Kolom 'kelas' tidak tersedia, akurasi tidak dihitung.")
                st.stop()

            st.subheader("Tabel Data Uji dengan Hasil Prediksi")
            st.dataframe(df_uji, use_container_width=True)

        # ================= TABEL HASIL AKURASI =================
        st.subheader("Hasil Akurasi Model FKNN")

        df_akurasi = pd.DataFrame({
            "Parameter": ["Jumlah Data", "Prediksi Benar", "Prediksi Salah", "Akurasi (%)"],
            "Nilai": [total_data, benar, salah, f"{akurasi:.2f}"]
        })

        st.table(df_akurasi)
        st.success(f"✅ Akurasi Model FKNN: {akurasi:.2f}%")

        # ================= CONFUSION MATRIX =================
        labels = sorted(list(set(y_true + y_pred)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        fig, ax = plt.subplots()
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Greens",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title("Confusion Matrix FKNN")
        st.pyplot(fig)

        # ================= CLASSIFICATION REPORT =================
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        df_report = pd.DataFrame(report).transpose()
        st.subheader("Classification Report")
        st.dataframe(df_report, use_container_width=True)

    # ================= CATATAN =================
