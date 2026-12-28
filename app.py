import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, VideoProcessorBase, RTCConfiguration
import cv2 as cv
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import supervision as sv
from PIL import Image
import time
import mediapipe as mp
import autopy
import joblib
import ultralytics
import cv2
import Chapter3 as c3
from io import BytesIO
from ultralytics.utils.plotting import Annotator
import module as m 
import av
import math
import mediapipe as mp

# --- Cấu hình trang Streamlit ---
st.set_page_config(page_title="Ứng dụng Xử lý Hình Ảnh", layout="centered")
st.title("Ứng Dụng Xử Lý Hình Ảnh")

# Thêm thông tin sinh viên
st.sidebar.image("logo.jpg", width=100)  # Đảm bảo đường dẫn đến logo trường là chính xác
st.sidebar.markdown("**Tên**: Lê Hoàng Anh Duy")
st.sidebar.markdown("**Mã số sinh viên**: 22133008")

# --- Thêm các phần điều khiển ---
st.sidebar.title("Cài đặt")
option = st.sidebar.radio("Chọn chức năng", [
    "Nhận diện gương mặt",
    "Nhận diện trái cây",
    "Xử lý ảnh số",
    "Đếm số ngón tay",
    "Điều khiển chuột bằng cử chỉ tay",
    "Nhận diện cảm xúc",
])

# --- Điều khiển chuột bằng tay ---
if option == "Điều khiển chuột bằng cử chỉ tay":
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

    

    # Giao diện video
    webrtc_streamer(
        key="hand-control",
        video_transformer_factory=HandMouseController,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True,
    )

# --- Nhận diện cảm xúc ---
elif option == "Nhận diện cảm xúc":
    # Load model cảm xúc
    emotion_model = tf.keras.models.load_model("D:/2024-2025/2/xlas/cuoiki/22133008/pages/emotion_model.h5")
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    # Load YuNet
    face_net = cv2.FaceDetectorYN.create("D:/2024-2025/2/xlas/cuoiki/22133008/pages/Emotion/face_detection_yunet_2023mar.onnx", "", (320, 320))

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


# --- Nhận diện gương mặt ---
elif option == "Nhận diện gương mặt":
    # Set up Streamlit interface
    st.title("Hệ thống nhận dạng khuôn mặt")
    st.subheader("Nhận diện người dùng qua webcam")

    # Initialize session_state variables if they do not exist
    if "start" not in st.session_state:
        st.session_state.start = False
    if "stop" not in st.session_state:
        st.session_state.stop = False
    if "cap" not in st.session_state:
        st.session_state.cap = None
    if "frame_stop" not in st.session_state:
        st.session_state.frame_stop = None

    # Initialize FRAME_WINDOW to display the webcam feed in Streamlit
    FRAME_WINDOW = st.image([])  # This will display the webcam feed

    # Add a sidebar for control options
    st.sidebar.header("Cài đặt")
    press_start = st.sidebar.button("Bắt đầu Webcam")
    press_stop = st.sidebar.button("Dừng Webcam")

    # Load model and face recognition functionality
    svc = joblib.load(
        "D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/model/svc.pkl"
    )
    mydict = ["AnhDuy","KimNgan", "LocLe","Thu", "TranBao"]  # Ensure these names match

    # Function to visualize face detection results
    def visualize(input, faces, fps, thickness=2):
        if faces[1] is not None:
            for idx, face in enumerate(faces[1]):
                coords = face[:-1].astype(np.int32)
                color = (0, 255, 0)  # Green bounding box for example

                if idx == 0:
                    color = (255, 0, 0)  # Red for first person
                elif idx == 1:
                    color = (0, 255, 0)  # Green for second person

                cv.rectangle(
                    input,
                    (coords[0], coords[1]),
                    (coords[0] + coords[2], coords[1] + coords[3]),
                    color,
                    thickness,
                )

                # Recognition step (classify face)
                if faces[1] is not None:
                    face_align = recognizer.alignCrop(input, face)
                    face_feature = recognizer.feature(face_align)
                    test_predict = svc.predict(face_feature)
                    result = mydict[test_predict[0]]

                    center_x = coords[0] + coords[2] // 2
                    center_y = coords[1] + coords[3] // 2
                    cv.putText(
                        input,
                        result,
                        (center_x - 30, center_y + 10),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2,
                    )

        cv.putText(
            input,
            "FPS: {:.2f}".format(fps),
            (1, 16),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    # Main loop for webcam and face detection
    if press_start:
        if "cap" in st.session_state and st.session_state.cap is not None:
            # Release the previous cap if it exists
            st.session_state.cap.release()

        # Start the webcam
        st.session_state.cap = cv.VideoCapture(0)  # Start the webcam
        if st.session_state.cap.isOpened():
            st.session_state.start = True
            st.session_state.stop = False  # Ensure stop is reset when starting
            st.sidebar.text("Webcam đã bắt đầu!")
        else:
            st.session_state.cap = None
            st.sidebar.text("Không thể mở webcam!")

    if press_stop:
        if "cap" in st.session_state and st.session_state.cap is not None:
            st.session_state.cap.release()  # Stop the webcam feed
            st.session_state.stop = True
            st.sidebar.text("Webcam đã dừng")
        else:
            st.sidebar.text("Webcam chưa được bắt đầu!")

    # === Tính năng nhận diện từ ảnh upload ===
    st.subheader("Hoặc nhận diện từ ảnh tải lên")
    uploaded_file = st.file_uploader("Chọn ảnh để nhận diện", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Đọc ảnh từ file
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv.imdecode(file_bytes, 1)  # Load ảnh từ buffer

        # Hiển thị ảnh gốc
        st.image(image, caption="Ảnh đã tải lên", channels="BGR")

        # Thiết lập mô hình nếu chưa có
        detector = cv.FaceDetectorYN.create(
            "D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/model/face_detection_yunet_2023mar.onnx",
            "",
            (320, 320),
            0.9,
            0.3,
            5000,
        )
        recognizer = cv.FaceRecognizerSF.create(
            "D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/model/face_recognition_sface_2021dec.onnx",
            "",
        )

        # Resize ảnh nếu cần
        h, w = image.shape[:2]
        detector.setInputSize([w, h])

        # Phát hiện khuôn mặt
        faces = detector.detect(image)

        if faces[1] is not None:
            for i, face in enumerate(faces[1]):
                face_align = recognizer.alignCrop(image, face)
                face_feature = recognizer.feature(face_align)
                test_predict = svc.predict(face_feature)

                if test_predict is not None and len(test_predict) > 0:
                    idx = test_predict[0]
                    if 0 <= idx < len(mydict):
                        result = mydict[idx]
                    else:
                        result = f"Unknown_{idx}"
                else:
                    result = "Không nhận diện được"

                # Ghi nhãn tên trên ảnh
                coords = face[:-1].astype(np.int32)
                center_x = coords[0] + coords[2] // 2
                center_y = coords[1] + coords[3] // 2
                cv.putText(
                    image,
                    result,
                    (center_x - 30, center_y + 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2,
                )

            # Vẽ khung và hiển thị ảnh kết quả
            visualize(image, faces, fps=0)
            st.image(cv.cvtColor(image, cv.COLOR_BGR2RGB), caption="Kết quả nhận diện", channels="RGB")
        else:
            st.warning("Không phát hiện khuôn mặt trong ảnh.")



    if "cap" in st.session_state and st.session_state.cap is not None and not st.session_state.stop:
        cap = st.session_state.cap
        if cap.isOpened():  # Check if webcam is successfully opened
            # Initialize OpenCV models
            detector = cv.FaceDetectorYN.create(
                "D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/model/face_detection_yunet_2023mar.onnx",
                "",
                (320, 320),
                0.9,
                0.3,
                5000,
            )
            recognizer = cv.FaceRecognizerSF.create(
                "D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/model/face_recognition_sface_2021dec.onnx",
                "",
            )

            frameWidth = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
            frameHeight = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
            detector.setInputSize([frameWidth, frameHeight])

            tm = cv.TickMeter()

            while st.session_state.start and not st.session_state.stop:
                hasFrame, frame = cap.read()
                if not hasFrame:
                    break

                tm.start()
                faces = detector.detect(frame)
                tm.stop()

                if faces[1] is not None:
                    face_align = recognizer.alignCrop(frame, faces[1][0])
                    face_feature = recognizer.feature(face_align)
                    test_predict = svc.predict(face_feature)
                    result = mydict[test_predict[0]]
                    cv.putText(
                        frame, result, (1, 50), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )

                # Visualize face detection and recognition
                visualize(frame, faces, tm.getFPS())

                # Show live frame in Streamlit
                img_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                FRAME_WINDOW.image(img_rgb, channels="RGB")

            cap.release()  # Release the webcam when exiting the loop
        else:
            st.sidebar.text("Webcam không khả dụng.")
    else:
        # Check if frame_stop is None and replace it with a valid image if needed
        if st.session_state.frame_stop is None:
            stop_image = cv.imread("D:/2024-2025/2/xlas/NhanDangKhuonMat_onnx/stop.jpg")
            if stop_image is not None:
                st.session_state.frame_stop = stop_image
            else:
                st.session_state.frame_stop = np.zeros((300, 300, 3), dtype=np.uint8)  # Black image as a fallback

        # Display the frame_stop image
        if st.session_state.stop:
            FRAME_WINDOW.image(st.session_state.frame_stop, channels="BGR")
        else:
            FRAME_WINDOW.image([])  # If not stopped, keep showing webcam feed

# --- Nhận diện trái cây ---
elif option == "Nhận diện trái cây":
    
    # ✅ Kiểm tra cài đặt Ultralytics
    ultralytics.checks()

    # 🎯 Load mô hình đã huấn luyện
    MODEL_PATH = "E:/cuoiki/cuoiki/Toi_2_4_6_TraiCay640x640_yolov8/train_yolov8n/runs/detect/train/weights/best.pt"
    model = YOLO(MODEL_PATH)

    # 🧾 Tiêu đề ứng dụng
    st.markdown("## Nhận Diện Trái Cây")
    st.markdown(
        "Tải lên một bức ảnh chứa trái cây để hệ thống thực hiện nhận diện tự động bằng mô hình đã huấn luyện."
    )

    # 📁 Widget tải ảnh
    uploaded_file = st.file_uploader("📷 Chọn ảnh", type=["png", "jpg", "jpeg"])

    # 🔍 Nếu người dùng đã tải ảnh lên
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Ảnh bạn đã chọn", use_container_width=True)

            with st.spinner("🔎 Đang dự đoán..."):
                # Dự đoán bằng mô hình
                results = model.predict(image, conf=0.25)[0]

                # Chuyển kết quả sang định dạng supervision
                detections = sv.Detections.from_ultralytics(results)

                # Ghi chú lên ảnh
                box_annotator = sv.BoxAnnotator()
                label_annotator = sv.LabelAnnotator(text_color=sv.Color.BLACK)

                annotated_image = image.copy()
                annotated_image = box_annotator.annotate(annotated_image, detections)
                annotated_image = label_annotator.annotate(annotated_image, detections)

            # 🖼️ Hiển thị ảnh kết quả
            st.image(
                annotated_image,
                caption="✅ Kết quả dự đoán",
                use_container_width=True,
            )

            # 🧾 In ra nhãn nếu có
            detected_labels = list(set(detections.class_id))
            if detected_labels:
                st.success(f"Phát hiện {len(detected_labels)} loại trái cây.")
            else:
                st.warning("Không phát hiện được trái cây nào trong ảnh.")

        except Exception as e:
            st.error(f"Đã xảy ra lỗi: {e}")

    else:
        st.info("👉 Vui lòng tải ảnh lên để bắt đầu dự đoán.")

# --- Xử lý ảnh số ---
elif option == "Xử lý ảnh số":
    class StreamlitApp:
        def __init__(self):
            self.model = YOLO(
                "D:/2024-2025/2/xlas/cuoiki/22133008/ThucHanhXuLyAnh/yolov8n_trai_cay.pt",
                task="detect",
            )

        def display_title(self):
            st.title("Xử lý ảnh số")

        def upload_image(self, color_image=True):
            """
            Tải ảnh lên và chuyển đổi ảnh thành định dạng có thể xử lý bởi OpenCV.
            Nếu là ảnh màu, trả về ảnh màu, nếu là ảnh xám, trả về ảnh xám.
            """
            st.subheader("Bước 1: Tải ảnh lên")
            uploaded_file = st.file_uploader(
                "Chọn hình ảnh (Hỗ trợ các định dạng JPG, PNG, BMP, TIFF, WebP)", 
                type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"]
            )
            
            if uploaded_file is not None:
                # Hiển thị thông báo tải ảnh đang thực hiện
                with st.spinner("Đang tải ảnh..."):
                    # Đọc ảnh từ file đã tải lên
                    image_bytes = uploaded_file.read()
                    img = np.array(bytearray(image_bytes), dtype=np.uint8)

                    # Kiểm tra kiểu ảnh (màu hay xám) và sử dụng OpenCV để xử lý
                    if color_image:
                        img = cv2.imdecode(img, cv2.IMREAD_COLOR)  # Đọc ảnh màu
                        st.success("Ảnh màu đã được tải thành công!")
                    else:
                        img = cv2.imdecode(img, cv2.IMREAD_GRAYSCALE)  # Đọc ảnh xám
                        st.success("Ảnh xám đã được tải thành công!")

                    # Trả về ảnh đã xử lý
                    return img
            
            else:
                st.warning("Vui lòng chọn một tệp ảnh để tải lên.")
            
            return None

        def display_image(self, img, title="Image"):
            """
            Displays image on Streamlit app.
            """
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption=title, use_container_width=True)

        def predict_yolo(self, img):
            """
            Predicts using YOLO model and displays bounding boxes with labels.
            """
            names = self.model.names
            annotator = Annotator(img.copy())
            results = self.model.predict(img, conf=0.5, verbose=False)

            boxes = results[0].boxes.xyxy.cpu()
            clss = results[0].boxes.cls.cpu().tolist()
            confs = results[0].boxes.conf.tolist()

            for box, cls, conf in zip(boxes, clss, confs):
                annotator.box_label(
                    box,
                    label=names[int(cls)] + " %4.2f" % conf,
                    txt_color=(255, 0, 0),
                    color=(255, 255, 255),
                )
            return annotator.result()

        def apply_c3_operations(self, img, operation):
            """
            Applies various image operations from Chapter 3.
            """
            operations = {
                "Negative": c3.Negative,
                "Negative Color": c3.NegativeColor,
                "Logarit": c3.Logarit,
                "Power": c3.Power,
                "Piecewise Line": c3.PiecewiseLine,
                "Histogram": c3.Histogram,
                "Hist Equal": cv2.equalizeHist,
                "Hist Equal Color": c3.HistEqualColor,
                "Local Hist": c3.LocalHist,
                "Hist Stat": c3.HistStat,
                "Smooth Box": lambda img: cv2.boxFilter(img, cv2.CV_8UC1, (21, 21)),
                "Smooth Gauss": lambda img: cv2.GaussianBlur(img, (43, 43), 7.0),
                "Median Filter": lambda img: cv2.medianBlur(img, 5),
                "Create Impulse Noise": c3.CreateImpulseNoise,
                "Sharp": c3.Sharp,
            }

            return operations.get(operation, lambda img: img)(img)

        def run(self):
            # Display title with some styling
            self.display_title()

            # Select image type (color or grayscale)
            image_type = st.radio("Chọn loại ảnh", ("Ảnh màu", "Ảnh xám"))

            # Upload Image
            is_color = image_type == "Ảnh màu"
            img = self.upload_image(color_image=is_color)
            
            if img is not None:
                # Show the uploaded image
                self.display_image(img, "Ảnh đã tải lên")

                # Group YOLO prediction under expandable section
                with st.expander("Dự đoán với YOLO"):
                    if st.button("Dự đoán với YOLO"):
                        imgout = self.predict_yolo(img)
                        self.display_image(imgout, "Kết quả YOLO")

                # Group image operations under another expandable section
                with st.expander("Chọn thao tác xử lý ảnh"):
                    operation = st.selectbox(
                        "Chọn thao tác xử lý ảnh",
                        [
                            "Negative", "Negative Color", "Logarit", "Power", "Piecewise Line", 
                            "Histogram", "Hist Equal", "Hist Equal Color", "Local Hist", 
                            "Hist Stat", "Smooth Box", "Smooth Gauss", "Median Filter", 
                            "Tạo nhiễu xung", "Sharp"
                        ]
                    )
                    if st.button(f"Áp dụng {operation}"):
                        imgout = self.apply_c3_operations(img, operation)
                        self.display_image(imgout, f"Kết quả của {operation}")


    if __name__ == "__main__":
        app = StreamlitApp()
        app.run()


# --- Đếm số ngón tay và cử chỉ ngón tay ---
elif option == "Đếm số ngón tay":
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
    st.title("🖐️ Nhận Diện Số Ngón Tay Giơ Lên")
    st.markdown("👉 Hãy giơ tay trước webcam để nhận diện số ngón tay giơ lên.")

    # Streamlit video stream
    webrtc_streamer(
        key="finger-count",
        video_transformer_factory=FingerCountDisplay,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True,
    )

# --- Khác ---
else:
    st.write("Vui lòng chọn chức năng từ sidebar.")
