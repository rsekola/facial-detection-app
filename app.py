import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Titre et instructions
st.title("Détection de Visages")
st.markdown("""
### Instructions
1. Téléversez une image.
2. Choisissez la couleur des rectangles.
3. Ajustez scaleFactor et minNeighbors.
4. Cliquez sur 'Détecter les visages'.
5. Enregistrez l'image si vous le souhaitez.
""")

# Téléversement de l'image
uploaded_file = st.file_uploader("Choisissez une image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image.convert('RGB'))
    st.image(image, caption='Image téléchargée', use_column_width=True)

    # Choix de la couleur pour les rectangles
    color = st.color_picker("Choisissez la couleur des rectangles", "#FF0000")
    # Convertir la couleur hex en BGR pour OpenCV
    color_bgr = tuple(int(color.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))

    # Sliders pour scaleFactor et minNeighbors
    scale_factor = st.slider("scaleFactor", 1.1, 2.0, 1.1, 0.1)
    min_neighbors = st.slider("minNeighbors", 1, 10, 5)

    # Bouton pour détecter les visages
    if st.button("Détecter les visages"):
        # Charger le détecteur de visages
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors)

        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x, y), (x + w, y + h), color_bgr, 2)

        st.image(image, caption='Image avec visages détectés', use_column_width=True)

        # Bouton pour enregistrer l'image
        if st.button("Enregistrer l'image"):
            cv2.imwrite("visages_detectes.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            st.success("Image enregistrée sous visages_detectes.jpg")
