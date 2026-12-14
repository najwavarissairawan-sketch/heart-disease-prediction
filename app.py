import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==================================
# 1. KONFIGURASI HALAMAN & STYLE
# ==================================

st.set_page_config(
    page_title="Heart Disease Prediction - Kelompok 7",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .hero-card {
        background: linear-gradient(135deg, #fff5f5 0%, #ffffff 100%);
        border: 1px solid #ffd6d6;
        border-left: 6px solid #e03131;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 6px;
    }
    .hero-sub {
        color: #475569;
        font-size: 0.98rem;
        margin-bottom: 0;
    }
    .info-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 14px;
        color: #1e293b;
    }
    .team-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 18px;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .result-high {
        background-color: #fff0f0;
        border: 1.5px solid #e03131;
        border-radius: 12px;
        padding: 18px;
        color: #7f1d1d;
    }
    .result-low {
        background-color: #ecfdf5;
        border: 1.5px solid #059669;
        border-radius: 12px;
        padding: 18px;
        color: #064e3b;
    }
</style>
""", unsafe_allow_html=True)

sns.set_theme(style="whitegrid")

# Data anggota Kelompok 7
ANGGOTA_KELOMPOK = [
    {"nim": "241011401406", "nama": "NABIA USWATUN HASANAH"},
    {"nim": "241011403201", "nama": "NAJWA VARISSA IRAWAN"},
    {"nim": "241011401013", "nama": "SINDI AULIA SARI"},
]

# ==================================
# 2. LOAD & PREPROCESS DATA (ASLI)
# ==================================

@st.cache_data
def load_raw_data():
    return pd.read_excel("heart.xlsx", sheet_name="Sheet3")

@st.cache_data
def preprocess_data(raw_df: pd.DataFrame):
    df_clean = raw_df.replace("?", pd.NA).copy()

    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    for col in df_clean.columns:
        if df_clean[col].isna().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

    df_clean["NUM"] = (df_clean["NUM"] > 0).astype(int)
    return df_clean

@st.cache_resource
def train_knn_model(df_clean: pd.DataFrame, k: int = 5):
    X = df_clean.drop("NUM", axis=1)
    y = df_clean["NUM"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "cm": confusion_matrix(y_test, y_pred),
    }

    return knn, scaler, X, y, X_train, X_test, y_train, y_test, metrics

try:
    df = load_raw_data()
except Exception as e:
    st.error(f"Gagal membaca file 'heart.xlsx' (Sheet3): {e}")
    st.stop()

df_clean = preprocess_data(df)

# ==================================
# 3. SIDEBAR (IDENTITAS KELOMPOK 7)
# ==================================

with st.sidebar:
    st.markdown("## ❤️ Heart Disease AI")
    st.caption("Klasifikasi Penyakit Jantung • K-Nearest Neighbors")
    st.divider()

    menu = st.radio(
        "Navigasi Halaman",
        ["Dashboard", "Exploratory Data Analysis", "Dataset", "Model KNN"],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### 👥 Kelompok 7")
    for idx, mhs in enumerate(ANGGOTA_KELOMPOK, start=1):
        st.markdown(f"**{idx}. {mhs['nama']}**  \n`NIM: {mhs['nim']}`")

    st.divider()
    st.markdown("### Ringkasan Data")
    st.write(f"- **Baris Awal:** `{len(df)}`")
    st.write(f"- **Jumlah Kolom:** `{len(df.columns)}`")
    st.write(f"- **Missing ('?'):** `{int(df.isin(['?']).sum().sum())}`")
    st.divider()
    st.caption("Disclaimer: Hasil prediksi bersifat analitis/edukatif, bukan pengganti diagnosis medis.")

# ==================================
# 4. DASHBOARD
# ==================================

if menu == "Dashboard":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">❤️ Heart Disease Prediction Dashboard</div>
        <p class="hero-sub">Aplikasi klasifikasi risiko penyakit jantung menggunakan algoritma <b>K-Nearest Neighbors (KNN)</b> dan standardisasi fitur pada dataset <b>Heart Disease Cleveland (heart.xlsx - Sheet3)</b>.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Penjelasan Aplikasi:</b><br>
        Aplikasi ini dibangun untuk membantu menganalisis data klinis pasien penyakit jantung serta melakukan klasifikasi
        risiko menggunakan model <b>K-Nearest Neighbors (KNN)</b>. Setiap data pasien dinormalisasi menggunakan
        <b>StandardScaler</b> agar seluruh fitur memiliki skala yang seimbang sebelum perhitungan jarak dilakukan.
    </div>
    """, unsafe_allow_html=True)

    positif_count = int((df_clean["NUM"] == 1).sum())
    negatif_count = int((df_clean["NUM"] == 0).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data", len(df))
    c2.metric("Total Kolom", len(df.columns))
    c3.metric("Data Kosong ('?')", int(df.isin(["?"]).sum().sum()))
    c4.metric("Terindikasi (NUM=1)", positif_count, f"{(positif_count/len(df_clean))*100:.1f}% dari data")

    st.divider()

    left_col, right_col = st.columns([1.35, 1])

    with left_col:
        st.subheader("Pratinjau 10 Data Teratas")
        st.caption("Cuplikan awal dari file heart.xlsx (Sheet3) sebelum dilakukan pembersihan dan standarisasi fitur.")
        st.dataframe(df.head(10), use_container_width=True)

    with right_col:
        st.subheader("Distribusi Kelas Target (NUM)")
        st.caption("Target NUM > 0 dikonversi menjadi kelas 1 (Terindikasi), sedangkan NUM = 0 menjadi kelas 0 (Tidak Terindikasi).")
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        target_labels = ["0 - Tidak Terindikasi", "1 - Terindikasi"]
        target_vals = [negatif_count, positif_count]
        bars = ax.bar(target_labels, target_vals, color=["#10b981", "#ef4444"], width=0.5)
        ax.set_ylabel("Jumlah Pasien")
        ax.bar_label(bars, padding=3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("Identitas Penyusun — Kelompok 7")
    team_df = pd.DataFrame([
        {"No": i, "NIM": m["nim"], "Nama Anggota": m["nama"], "Kelompok": "Kelompok 7"}
        for i, m in enumerate(ANGGOTA_KELOMPOK, start=1)
    ])
    st.dataframe(team_df, use_container_width=True, hide_index=True)

# ==================================
# 5. EXPLORATORY DATA ANALYSIS
# ==================================

elif menu == "Exploratory Data Analysis":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">📊 Exploratory Data Analysis (EDA)</div>
        <p class="hero-sub">Eksplorasi statistik deskriptif, sebaran variabel klinis, serta korelasi antar fitur pada dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Penjelasan EDA:</b><br>
        Tahap Exploratory Data Analysis bertujuan memahami karakteristik sebaran nilai setiap variabel klinis
        (seperti usia <code>AGE</code> dan kolesterol <code>CHOL</code>) serta melihat perbedaan distribusi antara pasien
        yang terindikasi penyakit jantung (<code>NUM = 1</code>) dan tidak terindikasi (<code>NUM = 0</code>).
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Statistik Deskriptif")
    st.caption("Menampilkan nilai rata-rata (mean), standar deviasi (std), nilai minimum, kuartil, dan maksimum tiap kolom.")
    st.dataframe(df_clean.describe().T.style.format("{:.2f}"), use_container_width=True)

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Distribusi Usia Pasien (AGE)")
        st.caption("Histogram dan kurva KDE memperlihatkan sebaran usia pasien berdasarkan status target NUM.")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df_clean, x="AGE", hue="NUM", bins=15, kde=True, palette=["#10b981", "#ef4444"], ax=ax)
        ax.set_xlabel("Usia (AGE)")
        ax.set_ylabel("Jumlah Pasien")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        st.subheader("Distribusi Kolesterol (CHOL)")
        st.caption("Histogram dan kurva KDE memperlihatkan sebaran kadar kolesterol serum berdasarkan status target NUM.")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df_clean, x="CHOL", hue="NUM", bins=15, kde=True, palette=["#10b981", "#ef4444"], ax=ax)
        ax.set_xlabel("Kolesterol (CHOL)")
        ax.set_ylabel("Jumlah Pasien")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("Eksplorasi Fitur Lanjutan")
    st.caption("Pilih salah satu fitur numerik di bawah untuk membandingkan median & sebaran pencilan (outliers) antar kelas.")

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    selected_col = st.selectbox("Pilih kolom numerik untuk dilihat distribusinya per kelas NUM:", options=numeric_cols)

    exp1, exp2 = st.columns(2)
    with exp1:
        st.markdown(f"**Boxplot `{selected_col}` per Kelas NUM**")
        fig, ax = plt.subplots(figsize=(6, 3.8))
        sns.boxplot(data=df_clean, x="NUM", y=selected_col, palette=["#10b981", "#ef4444"], ax=ax)
        ax.set_xticklabels(["0 - Tidak Terindikasi", "1 - Terindikasi"])
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with exp2:
        st.markdown("**Heatmap Korelasi Fitur**")
        st.caption("Nilai mendekati +1 atau -1 menunjukkan hubungan linear yang lebih kuat antar variabel.")
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        corr = df_clean.corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==================================
# 6. DATASET & PREPROCESSING
# ==================================

elif menu == "Dataset":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">📁 Dataset & Data Preprocessing</div>
        <p class="hero-sub">Pemeriksaan kualitas data mentah, pembersihan nilai hilang ('?'), konversi numerik, dan binarisasi target <b>NUM</b>.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Penjelasan Tahapan Preprocessing:</b><br>
        1. <b>Penanganan Missing Value:</b> Karakter <code>?</code> pada data mentah diubah menjadi nilai kosong (<code>NaN</code>).<br>
        2. <b>Konversi Tipe Data:</b> Seluruh kolom dikonversi ke format numerik menggunakan <code>pd.to_numeric</code>.<br>
        3. <b>Imputasi Modus:</b> Nilai yang kosong diisi menggunakan nilai modus (nilai yang paling sering muncul) pada masing-masing kolom.<br>
        4. <b>Klasifikasi Biner Target (<code>NUM</code>):</b> Nilai <code>NUM &gt; 0</code> diubah menjadi <code>1</code> (Terindikasi), dan <code>0</code> tetap <code>0</code> (Tidak Terindikasi).
    </div>
    """, unsafe_allow_html=True)

    tab_raw, tab_prep = st.tabs(["1. Kualitas & Dataset Mentah", "2. Hasil Preprocessing"])

    with tab_raw:
        st.subheader("Pemeriksaan Kualitas Data (Sebelum Preprocessing)")
        df_check = df.replace(r"^\s*\?\s*$", pd.NA, regex=True)
        missing = df_check.isna().sum()

        hasil_missing = pd.DataFrame({
            "Nama Kolom": missing.index,
            "Jumlah Data Kosong": missing.values,
            "Persentase (%)": np.round((missing.values / len(df)) * 100, 2)
        })

        col_m1, col_m2 = st.columns([1.2, 1])
        with col_m1:
            st.dataframe(hasil_missing, use_container_width=True)
        with col_m2:
            st.markdown("**Distribusi Target NUM (Mentah)**")
            st.dataframe(
                df["NUM"].value_counts(dropna=False).sort_index().reset_index().rename(columns={"index": "NUM", "NUM": "Jumlah"}),
                use_container_width=True
            )

        st.subheader("Dataset Asli (heart.xlsx - Sheet3)")
        st.caption(f"Jumlah Baris: {len(df)} | Jumlah Kolom: {len(df.columns)}")
        st.dataframe(df, use_container_width=True)

    with tab_prep:
        st.success("Data berhasil dibersihkan: '?' diubah menjadi NaN, seluruh kolom dikonversi ke numerik, nilai kosong diisi modus, dan NUM dijadikan biner (0 / 1).")

        p1, p2, p3 = st.columns(3)
        p1.metric("Jumlah Baris Bersih", df_clean.shape[0])
        p2.metric("Jumlah Kolom Bersih", df_clean.shape[1])
        p3.metric("Sisa Missing Value", int(df_clean.isna().sum().sum()))

        st.subheader("Distribusi Kelas Target Setelah Preprocessing (NUM)")
        vc_clean = df_clean["NUM"].value_counts().sort_index()
        st.dataframe(
            pd.DataFrame({"Kelas NUM": vc_clean.index, "Jumlah Pasien": vc_clean.values}),
            use_container_width=True
        )

        st.subheader("Dataset Setelah Preprocessing")
        st.dataframe(df_clean, use_container_width=True)

# ==================================
# 7. MODEL MACHINE LEARNING KNN & PREDIKSI
# ==================================

elif menu == "Model KNN":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">🤖 Model Machine Learning: K-Nearest Neighbors (KNN)</div>
        <p class="hero-sub">Evaluasi performa model (80% Train / 20% Test stratified, StandardScaler) serta simulasi prediksi data pasien baru.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Penjelasan Algoritma KNN & Evaluasi:</b><br>
        <b>K-Nearest Neighbors (KNN)</b> mengklasifikasikan data baru berdasarkan mayoritas label dari <b>K</b> tetangga terdekat
        di ruang fitur. Karena KNN berbasis jarak, fitur terlebih dahulu diseragamkan menggunakan <b>StandardScaler</b>
        (rata-rata = 0, standar deviasi = 1). Dataset dibagi menjadi <b>80% data latih</b> dan <b>20% data uji</b> dengan
        pembagian terstratifikasi (<code>stratify=y</code>, <code>random_state=42</code>).
    </div>
    """, unsafe_allow_html=True)

    k_val = st.slider("Pilih Nilai Tetangga Terdekat (K)", min_value=1, max_value=21, value=5, step=2)

    knn, scaler, X, y, X_train, X_test, y_train, y_test, metrics = train_knn_model(df_clean, k=k_val)

    tab_eval, tab_pred = st.tabs(["📈 Evaluasi & Confusion Matrix", "🩺 Prediksi Data Pasien"])

    with tab_eval:
        st.subheader("Pembagian Data & Konfigurasi")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Data Training (80%)", len(X_train))
        d2.metric("Data Testing (20%)", len(X_test))
        d3.metric("Nilai K (Neighbors)", k_val)
        d4.metric("Scaler", "StandardScaler")

        st.subheader("Hasil Evaluasi Model pada Data Testing")
        st.caption("Accuracy: ketepatan prediksi keseluruhan | Precision: ketepatan prediksi positif | Recall: kemampuan menangkap kasus positif | F1-Score: rata-rata harmonis Precision & Recall.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("Precision", f"{metrics['precision']:.2%}")
        m3.metric("Recall", f"{metrics['recall']:.2%}")
        m4.metric("F1-Score", f"{metrics['f1']:.2%}")

        st.divider()

        ev_left, ev_right = st.columns(2)

        with ev_left:
            st.subheader("Confusion Matrix")
            st.caption("Membandingkan label aktual pada data uji dengan hasil prediksi model KNN.")
            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            sns.heatmap(
                metrics["cm"],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Tidak Terindikasi", "Terindikasi"],
                yticklabels=["Tidak Terindikasi", "Terindikasi"],
                ax=ax
            )
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with ev_right:
            st.subheader("Akurasi Model Berdasarkan Nilai K (1 - 21)")
            st.caption("Grafik ini membantu melihat bagaimana perubahan jumlah tetangga (K) memengaruhi akurasi pada data uji.")
            k_list = list(range(1, 22, 2))
            acc_list = []
            for k_i in k_list:
                _, _, _, _, _, _, _, _, m_i = train_knn_model(df_clean, k=k_i)
                acc_list.append(m_i["accuracy"])

            fig, ax = plt.subplots(figsize=(5.5, 4.2))
            ax.plot(k_list, acc_list, marker="o", linewidth=2, color="#e03131")
            ax.axvline(k_val, color="#2563eb", linestyle="--", label=f"K terpilih = {k_val}")
            ax.set_xticks(k_list)
            ax.set_xlabel("Nilai K")
            ax.set_ylabel("Accuracy")
            ax.set_ylim(0, 1.05)
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tab_pred:
        st.subheader("Input Parameter Pasien untuk Prediksi")
        st.caption("Masukkan nilai fitur klinis pasien lalu klik tombol prediksi. Input otomatis ditransformasi menggunakan StandardScaler yang sama dengan data latih.")

        feature_cols = list(X.columns)
        input_values = {}

        cols_ui = st.columns(3)
        for idx, col_name in enumerate(feature_cols):
            target_ui_col = cols_ui[idx % 3]
            col_series = df_clean[col_name]
            min_v = float(col_series.min())
            max_v = float(col_series.max())
            med_v = float(col_series.median())

            if np.issubdtype(col_series.dtype, np.integer) or float(col_series.dropna().apply(float.is_integer).all()):
                input_values[col_name] = target_ui_col.number_input(
                    label=f"{col_name}",
                    min_value=int(min_v),
                    max_value=int(max_v),
                    value=int(round(med_v)),
                    step=1,
                    key=f"inp_{col_name}"
                )
            else:
                input_values[col_name] = target_ui_col.number_input(
                    label=f"{col_name}",
                    min_value=min_v,
                    max_value=max_v,
                    value=round(med_v, 2),
                    step=0.1,
                    key=f"inp_{col_name}"
                )

        if st.button("🔍 Prediksi Risiko Penyakit Jantung", type="primary", use_container_width=True):
            X_new = pd.DataFrame([input_values])[feature_cols]
            X_new_scaled = scaler.transform(X_new)
            pred_label = int(knn.predict(X_new_scaled)[0])
            pred_proba = knn.predict_proba(X_new_scaled)[0]

            st.divider()
            res_l, res_r = st.columns([1.3, 1])

            with res_l:
                if pred_label == 1:
                    st.markdown(f"""
                    <div class="result-high">
                        <h3>⚠️ Hasil Prediksi: Terindikasi Penyakit Jantung (NUM = 1)</h3>
                        <p>Model KNN (K={k_val}) memprediksi pasien <b>terindikasi</b> risiko penyakit jantung dengan probabilitas kelas 1 sebesar <b>{pred_proba[1]*100:.1f}%</b> berdasarkan tetangga terdekat di ruang fitur terstandarisasi.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-low">
                        <h3>✅ Hasil Prediksi: Tidak Terindikasi Penyakit Jantung (NUM = 0)</h3>
                        <p>Model KNN (K={k_val}) memprediksi pasien <b>tidak terindikasi</b> penyakit jantung dengan probabilitas kelas 0 sebesar <b>{pred_proba[0]*100:.1f}%</b> berdasarkan tetangga terdekat di ruang fitur terstandarisasi.</p>
                    </div>
                    """, unsafe_allow_html=True)

            with res_r:
                st.metric("Probabilitas Tidak Terindikasi (0)", f"{pred_proba[0]*100:.1f}%")
                st.metric("Probabilitas Terindikasi (1)", f"{pred_proba[1]*100:.1f}%")
