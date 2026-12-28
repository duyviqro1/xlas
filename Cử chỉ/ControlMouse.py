import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
import module as m
import autopy
import time

wCam, hCam = 640, 480
frameR = 100
smoothenImg = 7
wScr, hScr = autopy.screen.size()

class HandMouseController(VideoTransformerBase):
    def __init__(self):
        self.detector = m.handDetector(maxHands=1)
        self.plocX, self.plocY = 0, 0
        self.clocX, self.clocY = 0, 0

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        img = self.detector.findHands(img)
        lmList = self.detector.findPosition(img)

        if len(lmList) != 0:
            x1, y1 = lmList[8][1:]
            x2, y2 = lmList[12][1:]
            fingers = self.detector.fingersUp()
            cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR), (255, 0, 255), 2)

            # Di chuyển chuột
            if fingers[1] == 1 and fingers[2] == 0:
                x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
                y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))
                self.clocX = self.plocX + (x3 - self.plocX) / smoothenImg
                self.clocY = self.plocY + (y3 - self.plocY) / smoothenImg
                autopy.mouse.move(self.clocX, self.clocY)
                cv2.circle(img, (x1, y1), 15, (255, 0, 0), -1)
                self.plocX, self.plocY = self.clocX, self.clocY

            # Click chuột
            if fingers[1] == 1 and fingers[2] == 1:
                length, img, lineInfo = self.detector.findDistance(8, 12, img)
                if length < 40:
                    cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), -1)
                    autopy.mouse.click()
            # Right click khi chỉ giơ ngón giữa
            current_time = time.time()
            if fingers == [0, 0, 1, 0, 0] and current_time - getattr(self, 'last_right_click', 0) > 1:
                autopy.mouse.click(autopy.mouse.Button.RIGHT)
                self.last_right_click = current_time
                cv2.putText(img, "Right Click", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        return img

# --- Giao diện Streamlit ---
st.set_page_config(page_title="Mouse Control with Hand", layout="centered")
st.title("🖐️ Điều Khiển Chuột Bằng Cử Chỉ Tay")

# Giao diện video
webrtc_streamer(
    key="hand-control",
    video_transformer_factory=HandMouseController,
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True,
)
