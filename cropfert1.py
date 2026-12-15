with st.container(border=True):
    soil_color = st.selectbox("Soil color", ["Dark brown", "Reddish", "Sandy", "Black"])
    nitrogen = st.slider("Nitrogen", min_value=0, max_value=150, value=50)
    phosphorus = st.slider("Phosphorus", min_value=0, max_value=150, value=40)
    potassium = st.slider("Potassium", min_value=0, max_value=150, value=40)
    ph = st.slider("pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
    rainfall = st.slider("Rainfall", min_value=0.0, max_value=500.0, value=120.0, step=1.0)
    temperature = st.slider("Temperature", min_value=0.0, max_value=50.0, value=25.0, step=0.5)

    st.space(10)
    col_btn, col_space = st.columns([1, 3])
    with col_btn:
        predict_clicked = st.button("Predict", type="primary", icon=":material/search:")
    st.space(10)

    if predict_clicked:
        # Replace with your model prediction logic using the variables above
        st.success(
            f"Inputs ready — Soil: {soil_color}, N: {nitrogen}, P: {phosphorus}, "
            f"K: {potassium}, pH: {ph}, Rain: {rainfall}, Temp: {temperature}"
        )
