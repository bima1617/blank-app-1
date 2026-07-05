import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

st.set_page_config(page_title="Pelatihan Model SVM - Penyakit Jantung", layout="wide")
st.title("🫀 Pelatihan Model SVM untuk Klasifikasi Penyakit Jantung")

# =========================================================
# 1. LOAD DATA
# =========================================================
st.header("1. Load Data")

uploaded_file = st.file_uploader("Upload file CSV (opsional, default: heart_disease.csv)", type=["csv"])

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data("heart_disease.csv")

st.write("Preview data:")
st.dataframe(df.head())
st.write(f"Jumlah baris: **{df.shape[0]}**, Jumlah kolom: **{df.shape[1]}**")

with st.expander("Lihat info & statistik dataset"):
    st.write("Tipe data & missing value:")
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_values": df.isnull().sum()
    })
    st.dataframe(info_df)
    st.write("Statistik deskriptif:")
    st.dataframe(df.describe())

# =========================================================
# 2. EDA SINGKAT
# =========================================================
st.header("2. Exploratory Data Analysis (EDA)")

target_col = st.selectbox(
    "Pilih kolom target (label)",
    options=df.columns.tolist(),
    index=df.columns.get_loc("num") if "num" in df.columns else len(df.columns) - 1
)

col1, col2 = st.columns(2)

with col1:
    st.write("Distribusi kelas target:")
    fig, ax = plt.subplots()
    df[target_col].value_counts().sort_index().plot(kind="bar", ax=ax, color=["#4CAF50", "#F44336"])
    ax.set_xlabel(target_col)
    ax.set_ylabel("Jumlah")
    st.pyplot(fig)

with col2:
    st.write("Heatmap korelasi antar fitur:")
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", annot=False, ax=ax2)
    st.pyplot(fig2)

# =========================================================
# 3. PREPROCESSING
# =========================================================
st.header("3. Preprocessing Data")

feature_cols = [c for c in df.columns if c != target_col]
X = df[feature_cols]
y = df[target_col]

# Pastikan target biner jika perlu (misal dataset asli 0-4, ubah jadi 0/1)
if y.nunique() > 2:
    st.info("Target memiliki lebih dari 2 kelas, otomatis diubah menjadi biner (0 = tidak sakit, 1 = sakit).")
    y = (y > 0).astype(int)

st.write("Fitur (X) yang digunakan:", feature_cols)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("Standardisasi fitur dengan StandardScaler selesai dilakukan.")

# =========================================================
# 4. SPLIT DATA
# =========================================================
st.header("4. Split Data Latih & Uji")

test_size = st.slider("Proporsi data uji (test size)", 0.1, 0.5, 0.2, 0.05)
random_state = st.number_input("Random state", value=42, step=1)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=int(random_state), stratify=y
)

st.write(f"Data latih: **{X_train.shape[0]}** baris, Data uji: **{X_test.shape[0]}** baris")

# =========================================================
# 5. HYPERPARAMETER SVM
# =========================================================
st.header("5. Pengaturan Hyperparameter SVM")

colA, colB, colC = st.columns(3)
with colA:
    kernel = st.selectbox("Kernel", options=["rbf", "linear", "poly", "sigmoid"], index=0)
with colB:
    C_value = st.number_input("Nilai C (regularization)", min_value=0.01, value=1.0, step=0.1)
with colC:
    gamma = st.selectbox("Gamma", options=["scale", "auto"], index=0)

degree = 3
if kernel == "poly":
    degree = st.number_input("Degree (khusus kernel poly)", min_value=2, max_value=6, value=3, step=1)

# =========================================================
# 6. TRAINING MODEL
# =========================================================
st.header("6. Latih Model SVM")

if st.button("🚀 Mulai Latih Model"):
    model = SVC(kernel=kernel, C=C_value, gamma=gamma, degree=degree, probability=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Simpan ke session_state agar bisa dipakai di bagian prediksi manual
    st.session_state["model"] = model
    st.session_state["scaler"] = scaler
    st.session_state["feature_cols"] = feature_cols
    st.session_state["trained"] = True

    st.success("Model berhasil dilatih!")

    # =========================================================
    # 7. EVALUASI MODEL
    # =========================================================
    st.header("7. Evaluasi Model")

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.3f}")
    m2.metric("Precision", f"{prec:.3f}")
    m3.metric("Recall", f"{rec:.3f}")
    m4.metric("F1-Score", f"{f1:.3f}")

    col_cm, col_report = st.columns(2)

    with col_cm:
        st.write("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        fig3, ax3 = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3,
                    xticklabels=["Tidak Sakit", "Sakit"],
                    yticklabels=["Tidak Sakit", "Sakit"])
        ax3.set_xlabel("Prediksi")
        ax3.set_ylabel("Aktual")
        st.pyplot(fig3)

    with col_report:
        st.write("Classification Report:")
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose())

    # =========================================================
    # 8. SIMPAN MODEL
    # =========================================================
    joblib.dump(model, "svm_model.joblib")
    joblib.dump(scaler, "scaler.joblib")

    with open("svm_model.joblib", "rb") as f:
        st.download_button("💾 Download Model (svm_model.joblib)", f, file_name="svm_model.joblib")
    with open("scaler.joblib", "rb") as f:
        st.download_button("💾 Download Scaler (scaler.joblib)", f, file_name="scaler.joblib")

# =========================================================
# 9. PREDIKSI DATA BARU
# =========================================================
st.header("9. Prediksi Data Pasien Baru")

if st.session_state.get("trained", False):
    st.write("Masukkan nilai fitur pasien untuk memprediksi risiko penyakit jantung:")

    input_data = {}
    cols = st.columns(3)
    for i, col_name in enumerate(st.session_state["feature_cols"]):
        with cols[i % 3]:
            default_val = float(df[col_name].mean())
            input_data[col_name] = st.number_input(col_name, value=round(default_val, 2))

    if st.button("🔍 Prediksi"):
        input_df = pd.DataFrame([input_data])[st.session_state["feature_cols"]]
        input_scaled = st.session_state["scaler"].transform(input_df)
        pred = st.session_state["model"].predict(input_scaled)[0]
        proba = st.session_state["model"].predict_proba(input_scaled)[0]

        if pred == 1:
            st.error(f"⚠️ Prediksi: Berisiko Penyakit Jantung (probabilitas: {proba[1]:.2%})")
        else:
            st.success(f"✅ Prediksi: Tidak Berisiko Penyakit Jantung (probabilitas: {proba[0]:.2%})")
else:
    st.info("Latih model terlebih dahulu di bagian atas sebelum melakukan prediksi.")