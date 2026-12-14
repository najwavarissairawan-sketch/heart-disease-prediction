
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================
# KONFIGURASI HALAMAN
# ==================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ==================================
# MEMBACA DATASET
# ==================================

df = pd.read_excel(
    "heart.xlsx",
    sheet_name="Sheet3"
)

# ==================================
# SIDEBAR
# ==================================

st.sidebar.title("❤️ Heart Disease")
menu = st.sidebar.radio(
    "Menu Utama",
    ["Dashboard", "Exploratory Data Analysis", "Dataset", "Model KNN"]
)

# ==================================
# DASHBOARD
# ==================================

if menu == "Dashboard":

    st.title("❤️ Heart Disease Prediction")
    st.write("Aplikasi Machine Learning menggunakan algoritma K-Nearest Neighbors (KNN).")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Data", len(df))
    col2.metric("Total Kolom", len(df.columns))
    col3.metric("Data Kosong", int(df.isin(["?"]).sum().sum()))

    st.subheader("Informasi Dataset")

    st.write("Dataset Heart Disease Cleveland digunakan untuk analisis dan prediksi penyakit jantung.")

    st.dataframe(df.head(10), use_container_width=True)

# ==================================
# EXPLORATORY DATA ANALYSIS
# ==================================

elif menu == "Exploratory Data Analysis":

    st.title("Exploratory Data Analysis")

    st.subheader("Statistik Deskriptif")

    st.write(df.describe())

    st.subheader("Distribusi Usia Pasien")

    fig, ax = plt.subplots()
    sns.histplot(df["AGE"], bins=15, kde=True, ax=ax)
    ax.set_xlabel("Usia")
    ax.set_ylabel("Jumlah Pasien")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Distribusi Kolesterol")

    fig, ax = plt.subplots()
    sns.histplot(df["CHOL"], bins=15, kde=True, ax=ax)
    ax.set_xlabel("Kolesterol")
    ax.set_ylabel("Jumlah Pasien")

    st.pyplot(fig)
    plt.close(fig)

# ==================================
# DATASET
# ==================================

elif menu == "Dataset":

    # Pemeriksaan kualitas data
    st.subheader("Pemeriksaan Kualitas Data")

    df_check = df.replace(
        r"^\s*\?\s*$",
        pd.NA,
        regex=True
    )

    missing = df_check.isna().sum()

    hasil_missing = pd.DataFrame({
        "Nama Kolom": missing.index,
        "Jumlah Data Kosong": missing.values
    })

    st.dataframe(
        hasil_missing,
        use_container_width=True
    )

    # Distribusi target NUM
    st.subheader("Distribusi Target NUM")

    # ==================================
    # DATA PREPROCESSING
    # ==================================

    st.subheader("Data Preprocessing")

    # Mengganti tanda ? menjadi NaN
    df_clean = df.replace("?", pd.NA)

    # Mengubah seluruh kolom menjadi numerik
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(
            df_clean[col],
            errors="coerce"
        )

    # Mengisi data kosong menggunakan modus
    for col in df_clean.columns:
        if df_clean[col].isna().sum() > 0:
            df_clean[col] = df_clean[col].fillna(
                df_clean[col].mode()[0]
            )

    # Mengubah target menjadi klasifikasi biner
    df_clean["NUM"] = (
        df_clean["NUM"] > 0
    ).astype(int)

    st.success("Data berhasil dibersihkan!")

    st.write("Jumlah data setelah preprocessing:")
    st.write(df_clean.shape)

    st.write("Pemeriksaan data kosong setelah preprocessing:")
    st.write(df_clean.isna().sum())

    st.write("Dataset setelah preprocessing:")
    st.dataframe(df_clean, use_container_width=True)

    st.write("Distribusi kelas target:")
    st.write(
        df_clean["NUM"].value_counts().sort_index()
    )


    st.write(df["NUM"].value_counts().sort_index())

    st.title("Dataset Heart Disease Cleveland")

    st.write("Jumlah Baris:", len(df))
    st.write("Jumlah Kolom:", len(df.columns))

    st.dataframe(df, use_container_width=True)

# ==================================
# MODEL MACHINE LEARNING KNN
# ==================================

elif menu == "Model KNN":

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

    st.title("Model Machine Learning KNN")

    st.write(
        "Klasifikasi penyakit jantung menggunakan "
        "algoritma K-Nearest Neighbors."
    )

    # Membersihkan dataset
    data = df.replace("?", pd.NA)

    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in data.columns:
        if data[col].isna().sum() > 0:
            data[col] = data[col].fillna(data[col].mode()[0])

    # Memisahkan fitur dan target
    X = data.drop("NUM", axis=1)
    y = (data["NUM"] > 0).astype(int)

    # Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Normalisasi data
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Membuat model KNN
    knn = KNeighborsClassifier(n_neighbors=5)

    knn.fit(X_train_scaled, y_train)

    # Prediksi
    y_pred = knn.predict(X_test_scaled)

    # Menghitung evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # Menampilkan pembagian data
    st.subheader("Pembagian Data")

    col1, col2 = st.columns(2)

    col1.metric("Data Training", len(X_train))
    col2.metric("Data Testing", len(X_test))

    st.write("Algoritma: K-Nearest Neighbors")
    st.write("Jumlah Neighbors (K): 5")
    st.write("Normalisasi: StandardScaler")

    # Menampilkan hasil evaluasi
    st.subheader("Hasil Evaluasi Model")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Precision", f"{precision:.2%}")
    col3.metric("Recall", f"{recall:.2%}")
    col4.metric("F1-Score", f"{f1:.2%}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Tidak Terindikasi", "Terindikasi"],
        yticklabels=["Tidak Terindikasi", "Terindikasi"],
        ax=ax
    )

    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    st.pyplot(fig)
    plt.close(fig)
