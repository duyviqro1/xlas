import os
from PIL import Image
from ultralytics import YOLO
import supervision as sv
import streamlit as st
import ultralytics

# ⚙️ Cấu hình trang
st.set_page_config(
    page_title="Nhận diện trái cây",
    layout="centered",
)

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
