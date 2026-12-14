import ipywidgets as widgets
from IPython.display import display, clear_output

# Mempersiapkan pemetaan LabelEncoder kembali ke teks asli jika diperlukan
# Karena kita perlu menampilkan hasil prediksi dalam bentuk kategori asli teks
# Mari kita buat mapping manual atau menggunakan encoder jika masih menyimpan state-nya.
# Kita akan lakukan fit ulang encoder secara lokal untuk mapping balik.

from sklearn.preprocessing import LabelEncoder

# Membaca ulang data asli untuk fitting label encoder agar mapping teks akurat
df_original = pd.read_csv(file_path + "crop_fertilizer_dataset.csv")

# Mapping Soil_color
le_soil = LabelEncoder()
le_soil.fit(df_original['Soil_color'].replace('Red ', 'Red'))

# Mapping Crop
le_crop = LabelEncoder()
df_orig_crop = df_original['Crop'].replace({
    'Gram': 'Chickpea',
    'Jowar': 'Sorghum',
    'Masoor': 'Redlentil',
    'Moong': 'Mungbean',
    'Tur': 'Pigeonpea',
    'Urad': 'Blacklentil'
})
le_crop.fit(df_orig_crop)

# Mapping Fertilizer
le_fert = LabelEncoder()
le_fert.fit(df_original['Fertilizer'])

# --- Membuat Komponen GUI ---
style = {'description_width': 'initial'}

soil_color_select = widgets.Dropdown(
    options=list(le_soil.classes_),
    value='Black',
    description='Soil Color:',
    style=style
)

nitrogen_slider = widgets.IntSlider(value=80, min=0, max=200, step=1, description='Nitrogen (N):', style=style)
phosphorus_slider = widgets.IntSlider(value=50, min=0, max=200, step=1, description='Phosphorus (P):', style=style)
potassium_slider = widgets.IntSlider(value=100, min=0, max=200, step=1, description='Potassium (K):', style=style)
ph_slider = widgets.FloatSlider(value=6.5, min=0.0, max=14.0, step=0.1, description='pH:', style=style)
rainfall_slider = widgets.IntSlider(value=1000, min=0, max=3000, step=50, description='Rainfall (mm):', style=style)
temperature_slider = widgets.IntSlider(value=25, min=0, max=50, step=1, description='Temperature (°C):', style=style)

predict_button = widgets.Button(
    description='Predict Crop & Fertilizer',
    button_style='success',
    tooltip='Klik untuk melakukan prediksi',
    icon='search'
)

output_area = widgets.Output()

def on_predict_clicked(b):
    with output_area:
        clear_output()
        
        # Encode Soil Color input
        soil_encoded = le_soil.transform([soil_color_select.value])[0]
        
        # Buat dataframe untuk input
        input_data = pd.DataFrame([[
            soil_encoded,
            nitrogen_slider.value,
            phosphorus_slider.value,
            potassium_slider.value,
            ph_slider.value,
            rainfall_slider.value,
            temperature_slider.value
        ]], columns=['Soil_color', 'Nitrogen', 'Phosphorus', 'Potassium', 'pH', 'Rainfall', 'Temperature'])
        
        # Prediksi menggunakan model yang sudah dilatih
        pred_crop_code = model_crop.predict(input_data)[0]
        pred_fert_code = model_fertilizer.predict(input_data)[0]
        
        # Decode ke nama asli
        pred_crop_name = le_crop.inverse_transform([pred_crop_code])[0]
        pred_fert_name = le_fert.inverse_transform([pred_fert_code])[0]
        
        # Tampilkan Hasil
        print("="*40)
        print("        HASIL REKOMENDASI PREDIKSI        ")
        print("="*40)
        print(f"Tanaman yang Cocok (Crop)     : {pred_crop_name}")
        print(f"Rekomendasi Pupuk (Fertilizer): {pred_fert_name}")
        print("="*40)

predict_button.on_click(on_predict_clicked)

# Menyusun Tampilan GUI
gui_layout = widgets.VBox([
    widgets.HTML("<h2>Aplikasi Prediksi Tanaman & Pupuk</h2>"),
    soil_color_select,
    nitrogen_slider,
    phosphorus_slider,
    potassium_slider,
    ph_slider,
    rainfall_slider,
    temperature_slider,
    widgets.Box([predict_button], layout=widgets.Layout(margin='10px 0px 10px 0px')),
    output_area
])

display(gui_layout)