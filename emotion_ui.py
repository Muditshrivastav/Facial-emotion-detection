import streamlit as st
import cv2
import time
from datetime import datetime
from PIL import Image
import numpy as np
from deepface import DeepFace

# -------- LOAD CSS --------

def load_css():
    with open("facial_emotion_style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# -------- PAGE CONFIG --------

st.set_page_config(
    page_title="Emotion AI",
    page_icon="😊",
    layout="wide"
)

# -------- HEADER --------

st.markdown("""
<div class="main-title" style="text-align:center;">
AI Powered Emotion Recognition System
</div>
""", unsafe_allow_html=True)

# -------- FACE DETECTOR --------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- SESSION --------

if "camera_on" not in st.session_state:
    st.session_state.camera_on = False

# -------- BUTTONS --------

sc1, c2, c3, c4, c5 = st.columns([2,1,0.5,1,2])

with c2:
    if st.button("Turn On Camera"):
        st.session_state.camera_on = True

with c4:
    if st.button("Turn Off Camera"):
        st.session_state.camera_on = False

# -------- IMAGE UPLOADER --------

uploaded_file = st.file_uploader(
    "Upload Image for Emotion Detection",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)
    st.image(image, width=350)

    img_array = np.array(image)

    start_time = time.time()

    try:
        result = DeepFace.analyze(
            img_array,
            actions=["emotion"],
            enforce_detection=False
        )

        emotion = result[0]["dominant_emotion"]
        confidence = result[0]["emotion"][emotion]

    except:
        emotion = "Unknown"
        confidence = 0

    latency = time.time() - start_time

    st.success(f"Emotion: {emotion} | Confidence: {confidence:.2f}")

# -------- LAYOUT --------

left, right = st.columns([3,3])

frame_placeholder = left.image([])

emotion_placeholder = right.markdown("""
<div class="card">

<h2 class="analysis-title">Emotion Analysis</h2>

<p class="emotion-text">Emotion: None</p>

<p class="confidence-text">Confidence: 0.00</p>

<p class="time-text">Time: --</p>

<p class="latency-text">Latency: --</p>

</div>
""", unsafe_allow_html=True)

# -------- CAMERA --------

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:

    if not st.session_state.camera_on:
        break

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:

        face = frame[y:y+h, x:x+w]

        start_time = time.time()

        try:
            result = DeepFace.analyze(
                face,
                actions=["emotion"],
                enforce_detection=False
            )

            emotion = result[0]["dominant_emotion"]
            confidence = result[0]["emotion"][emotion]

        except:
            emotion = "Unknown"
            confidence = 0

        latency = time.time() - start_time

        current_time = datetime.now().strftime("%H:%M:%S")

        # -------- DRAW BOUNDING BOX --------

        label = f"{emotion} ({confidence:.2f})"

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),3)

        cv2.putText(
            frame,
            label,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        # -------- UPDATE EMOTION CARD --------

        emotion_placeholder.markdown(f"""
        <div class="card">

        <h2 class="analysis-title">Emotion Analysis</h2>

        <p class="emotion-text">Emotion: {emotion}</p>

        <p class="confidence-text">Confidence: {confidence:.2f}</p>

        <p class="time-text">Time: {current_time}</p>

        <p class="latency-text">Latency: {latency:.3f} sec</p>

        </div>
        """, unsafe_allow_html=True)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame_placeholder.image(frame, width=650)

cap.release()