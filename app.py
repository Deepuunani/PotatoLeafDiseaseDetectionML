import streamlit as st
import joblib
import cv2
import numpy as np

model = joblib.load("model.pkl")

classes = {
    0: "Early Blight",
    1: "Late Blight",
    2: "Healthy"
}

st.set_page_config(
    page_title="Potato Leaf Disease Detection",
    page_icon="🌿"
)

st.title("Potato Leaf Disease Detection")
st.write("Upload a potato leaf image")

uploaded_file = st.file_uploader(
    "Choose Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    image = cv2.resize(
        image,
        (64, 64)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = gray.flatten()

    prediction = model.predict(
        [features]
    )

    st.success(
        f"Prediction : {classes[prediction[0]]}"
    )