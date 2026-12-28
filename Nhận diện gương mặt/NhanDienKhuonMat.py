import argparse
import numpy as np
import cv2 as cv
import joblib
import streamlit as st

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
