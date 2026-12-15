# Mempersiapkan pemetaan LabelEncoder kembali ke teks asli jika diperlukan
# Karena kita perlu menampilkan hasil prediksi dalam bentuk kategori asli teks
# Mari kita buat mapping manual atau menggunakan encoder jika masih menyimpan state-nya.
# Kita akan lakukan fit ulang encoder secara lokal untuk mapping balik.
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import LabelEncoder


file_id = "1tASL2c2hHu_AOwpoTsambVkpmFH5mKYC"
url = f"https://drive.google.com/uc?export=download&id={file_id}"

df_original = pd.read_csv(url)

# Mapping Soil_color
le_soil = LabelEncoder()
le_soil.fit(df_original['Soil_color'].replace('Red ', 'Red'))

# Mapping Crop
le_crop = LabelEncoder()
df_orig_crop = df_original['Crop'].replace({
    'Gram': 'Chickpea',
    'Jowar': 'Sorghum',
    'Masoor': 'Redlentil',
    'Moong': 'Mungbean',
    'Tur': 'Pigeonpea',
    'Urad': 'Blacklentil'
})
le_crop.fit(df_orig_crop)

# Mapping Fertilizer
le_fert = LabelEncoder()
le_fert.fit(df_original['Fertilizer'])

# --- Membuat Komponen GUI ---
style = {'description_width': 'initial'}

soil_color_select = st.selectbox(
    options=list(le_soil.classes_),
    index=0,
    label='Soil Color:'
)

nitrogen_slider = st.slider(value=80, min_value=0, max_value=200, step=1, label='Nitrogen (N):')
phosphorus_slider = st.slider(value=50, min_value=0, max_value=200, step=1, label='Phosphorus (P):')
potassium_slider = st.slider(value=100, min_value=0, max_value=200, step=1, label='Potassium (K):')
ph_slider = st.slider(value=6.5, min_value=0.0, max_value=14.0, step=0.1, label='pH:')
rainfall_slider = st.slider(value=1000, min_value=0, max_value=3000, step=50, label='Rainfall (mm):')
temperature_slider = st.slider(value=25, min_value=0, max_value=50, step=1, label='Temperature (°C):')

predict_button = st.button(
    label='Predict Crop & Fertilizer',
    type='primary',
    on_click=on_predict_clicked,
    help='Klik untuk melakukan prediksi',
    icon=':material/search:'
)

output_area = st.empty()

def on_predict_clicked(b):
    with output_area:
        clear_output()

        # Encode Soil Color input
        soil_encoded = le_soil.transform([soil_color_select.value])[0]

        # Buat dataframe untuk input
        input_data = pd.DataFrame([[
            soil_encoded,
            nitrogen_slider.value,
            phosphorus_slider.value,
            potassium_slider.value,
            ph_slider.value,
            rainfall_slider.value,
            temperature_slider.value
        ]], columns=['Soil_color', 'Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Temperature'])

        # Prediksi menggunakan model yang sudah dilatih
        pred_crop_code = model_crop.predict(input_data)[0]
        pred_fert_code = model_fertilizer.predict(input_data)[0]

        # Decode ke nama asli
        pred_crop_name = le_crop.inverse_transform([pred_crop_code])[0]
        pred_fert_name = le_fert.inverse_transform([pred_fert_code])[0]

        # Tampilkan Hasil
        print("="*40)
        print("        HASIL REKOMENDASI PREDIKSI        ")
        print("="*40)
        print(f"Tanaman yang Cocok (Crop)     : {pred_crop_name}")
        print(f"Rekomendasi Pupuk (Fertilizer): {pred_fert_name}")
        print("="*40)

predict_button.on_click(on_predict_clicked)

# Menyusun Tampilan GUI
gui_layout = st.container([
    st.html("<h2>Aplikasi Prediksi Tanaman & Pupuk</h2>"),
    soil_color_select,
    nitrogen_slider,
    phosphorus_slider,
    potassium_slider,
    ph_slider,
    rainfall_slider,
    temperature_slider,
    st.space(10),  # ~10px top margin
    st.column([predict_button]),
    st.space(10),  # ~10px bottom margin
    output_area
])

st.write(gui_layout)
