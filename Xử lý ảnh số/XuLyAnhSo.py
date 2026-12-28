import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator
from io import BytesIO
import Chapter3 as c3


class StreamlitApp:
    def __init__(self):
        self.model = YOLO(
            "D:/2024-2025/2/xlas/cuoiki/22133008 - Lê Hoàng Anh Duy/ThucHanhXuLyAnh/yolov8n_trai_cay.pt",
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
