from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Prediksi Tanaman & Pupuk",
    page_icon="🌱",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "crop_fertilizer_dataset.csv"
CROP_MODEL_PATH = BASE_DIR / "model_crop.joblib"
FERT_MODEL_PATH = BASE_DIR / "model_fertilizer.joblib"


@st.cache_data
def load_encoders(csv_path: Path):
    df_original = pd.read_csv(csv_path)

    le_soil = LabelEncoder()
    le_soil.fit(df_original["Soil_color"].astype(str).str.strip().replace({"Red ": "Red"}))

    le_crop = LabelEncoder()
    df_orig_crop = df_original["Crop"].replace({
        "Gram": "Chickpea",
        "Jowar": "Sorghum",
        "Masoor": "Redlentil",
        "Moong": "Mungbean",
        "Tur": "Pigeonpea",
        "Urad": "Blacklentil",
    })
    le_crop.fit(df_orig_crop)

    le_fert = LabelEncoder()
    le_fert.fit(df_original["Fertilizer"])

    return le_soil, le_crop, le_fert

import sys, sklearn, numpy, scipy
st.write("Python:", sys.version)
st.write("sklearn:", sklearn.__version__, "| numpy:", numpy.__version__, "| scipy:", scipy.__version__)

@st.cache_resource
def load_or_train_models(crop_model_path: Path, fert_model_path: Path, csv_path: Path):
    try:
        with open(crop_model_path, "rb") as f_crop, open(fert_model_path, "rb") as f_fert:
            return joblib.load(f_crop), joblib.load(f_fert)
    except Exception as exc:
        st.warning(f"Model lama tidak kompatibel ({type(exc).__name__}). Melatih ulang model di environment aktif...")
        # Jalankan ulang pipeline training yang sama dengan fitur/encoder yang identik


st.title("🌱 Aplikasi Prediksi Tanaman & Pupuk")
st.write("Atur parameter tanah dan iklim di bawah ini, lalu klik tombol prediksi.")

try:
    le_soil, le_crop, le_fert = load_encoders(DATA_PATH)
    model_crop, model_fertilizer = load_models(CROP_MODEL_PATH, FERT_MODEL_PATH)
except FileNotFoundError as exc:
    st.error(
        f"File tidak ditemukan: `{exc.filename}`. "
        "Pastikan `crop_fertilizer_dataset.csv`, `model_crop.pkl`, dan `model_fertilizer.pkl` "
        "sudah di-upload ke repository yang sama dengan file aplikasi ini."
    )
    st.stop()

soil_options = list(le_soil.classes_)
default_soil = "Black" if "Black" in soil_options else soil_options[0]

soil_color = st.selectbox("Soil Color", options=soil_options, index=soil_options.index(default_soil))

col1, col2 = st.columns(2)
with col1:
    nitrogen = st.slider("Nitrogen (N)", min_value=0, max_value=200, value=80, step=1)
    phosphorus = st.slider("Phosphorus (P)", min_value=0, max_value=200, value=50, step=1)
    potassium = st.slider("Potassium (K)", min_value=0, max_value=200, value=100, step=1)
    ph = st.slider("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    rainfall = st.slider("Rainfall (mm)", min_value=0, max_value=3000, value=1000, step=50)
    temperature = st.slider("Temperature (°C)", min_value=0, max_value=50, value=25, step=1)

if st.button("Predict Crop & Fertilizer", type="primary", use_container_width=True):
    soil_encoded = le_soil.transform([soil_color])[0]

    input_data = pd.DataFrame(
        [[
            soil_encoded,
            nitrogen,
            phosphorus,
            potassium,
            ph,
            rainfall,
            temperature,
        ]],
        columns=["Soil_color", "Nitrogen", "Phosphorus", "Potassium", "pH", "Rainfall", "Temperature"],
    )

    pred_crop_code = model_crop.predict(input_data)[0]
    pred_fert_code = model_fertilizer.predict(input_data)[0]

    pred_crop_name = le_crop.inverse_transform([pred_crop_code])[0]
    pred_fert_name = le_fert.inverse_transform([pred_fert_code])[0]

    st.divider()
    st.subheader("Hasil Rekomendasi Prediksi")
    res_col1, res_col2 = st.columns(2)
    res_col1.metric("Tanaman yang Cocok (Crop)", str(pred_crop_name))
    res_col2.metric("Rekomendasi Pupuk (Fertilizer)", str(pred_fert_name))
