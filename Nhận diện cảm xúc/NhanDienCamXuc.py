import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import cv2
import numpy as np
import tensorflow as tf
import av

# Load model cảm xúc
emotion_model = tf.keras.models.load_model("D:/2024-2025/2/xlas/cuoiki/22133008/pages/Emotion/emotion_model.h5")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Load YuNet
face_net = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320))

def predict_emotion(face_img):
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48)).reshape(1, 48, 48, 1) / 255.0
    predictions = emotion_model.predict(resized, verbose=0)
    idx = np.argmax(predictions)
    return emotion_labels[idx], float(np.max(predictions))

class EmotionProcessor(VideoProcessorBase):
    def __init__(self):
        self.frame_width = 640
        self.frame_height = 480
        face_net.setInputSize((self.frame_width, self.frame_height))

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w = img.shape[:2]
        face_net.setInputSize((w, h))
        _, faces = face_net.detect(img)

        if faces is not None:
            for face in faces:
                x, y, box_w, box_h = face[:4].astype(int)
                conf = face[4]
                if conf > 0.7:
                    face_img = img[y:y+box_h, x:x+box_w]
                    if face_img.size == 0:
                        continue
                    label, conf_em = predict_emotion(face_img)
                    cv2.rectangle(img, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
                    cv2.putText(img, f"{label} ({conf_em:.2f})", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# UI
st.title("🧠 Nhận diện cảm xúc từ webcam (YuNet)")
st.markdown("Ấn **Start** để bật webcam. Nhấn `Stop` để dừng.")

webrtc_streamer(
    key="emotion-yunet",
    video_processor_factory=EmotionProcessor,
    rtc_configuration=RTCConfiguration({
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    }),
    media_stream_constraints={"video": True, "audio": False},
)
