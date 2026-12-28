import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import mediapipe as mp
import math

# Khởi tạo lớp handDetector
class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.tipIds = [4, 8, 12, 16, 20]  # Các ID của các ngón tay (ngón cái đến ngón út)

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        xList = []
        yList = []
        self.lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                h, w, c = img.shape  # (h, w, channel)
                cx, cy = int(lm.x * w), int(lm.y * h)
                xList.append(cx)
                yList.append(cy)
                self.lmList.append([id, cx, cy])
        return self.lmList

    def fingersUp(self):
        fingers = []
        # Kiểm tra ngón cái
        if self.lmList[self.tipIds[0]][1] > self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Kiểm tra các ngón tay khác
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

class FingerCountDisplay(VideoTransformerBase):
    def __init__(self):
        self.detector = handDetector(maxHands=1)

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)  # Lật ảnh để thuận tiện
        img = self.detector.findHands(img)
        lmList = self.detector.findPosition(img)

        if len(lmList) != 0:
            fingers = self.detector.fingersUp()
            fingerCount = fingers.count(1)  # Đếm số ngón tay giơ lên

            # Hiển thị số ngón tay giơ lên
            cv2.putText(img, f"Ngon tay giơ: {fingerCount}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)

        return img

# Giao diện Streamlit
st.set_page_config(page_title="Finger Count Detection", layout="centered")
st.title("🖐️ Nhận Diện Số Ngón Tay Giơ Lên")
st.markdown("👉 Hãy giơ tay trước webcam để nhận diện số ngón tay giơ lên.")

# Streamlit video stream
webrtc_streamer(
    key="finger-count",
    video_transformer_factory=FingerCountDisplay,
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True,
)
