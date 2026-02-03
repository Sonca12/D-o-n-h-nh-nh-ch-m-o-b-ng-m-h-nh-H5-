import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from PIL import Image, ImageOps
import numpy as np
import time
import os

# 1. CẤU HÌNH TRANG WEB
st.set_page_config(
    page_title="Pet AI Pro",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. THÊM CSS ĐỂ TRANG TRÍ (Làm đẹp giao diện)
st.markdown("""
<style>
    /* Đổi màu nền sang Gradient tím hồng hiện đại */
    .stApp {
        background: linear-gradient(to right, #1e3c72, #2a5298);
        color: white;
    }
    
    /* Trang trí khung chứa ảnh */
    .css-1r6slb0 {
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Làm đẹp nút bấm */
    .stButton>button {
        background-color: #ff4b1f;
        color: white;
        border-radius: 30px;
        height: 50px;
        width: 100%;
        font-weight: bold;
        border: none;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #ff9068;
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    
    /* Chỉnh font chữ tiêu đề */
    h1 {
        text-align: center;
        font-family: 'Helvetica', sans-serif;
        text-shadow: 2px 2px 4px #000000;
        padding-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# 3. TIÊU ĐỀ SINH ĐỘNG
st.markdown("<h1>🐾 SIÊU AI SOI CHÓ MÈO 🐾</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #ddd;'>Công nghệ AI nhận diện thú cưng nhanh như chớp!</p>", unsafe_allow_html=True)

# 4. HÀM LOAD MODEL (Cache để chạy nhanh hơn)
@st.cache_resource
def load_model():
    # Load file .keras (Chuẩn mới)
    if os.path.exists('chomeo.keras'):
        return tf.keras.models.load_model('chomeo.keras')
    return None

# Load model ngay khi vào web
with st.spinner("⏳ Đang khởi động não bộ AI..."):
    model = load_model()

# 5. GIAO DIỆN CHÍNH
if not model:
    st.error("⚠️ Không tìm thấy file 'chomeo.keras'. Bạn nhớ chạy file tạo model trước nhé!")
else:
    # Khung upload ảnh đẹp hơn
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        # Tạo hiệu ứng container
        col1, col2 = st.columns([1, 1], gap="large")
        
        image = Image.open(uploaded_file)
        
        with col1:
            st.markdown("### 🖼️ Ảnh của bạn")
            # Bo góc ảnh cho mềm mại
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("### 🤖 Kết quả phân tích")
            
            # Nút bấm to đẹp
            if st.button("🚀 BẤM ĐỂ SOI NGAY"):
                # Thanh tiến trình giả lập cho chuyên nghiệp
                progress_text = "AI đang suy nghĩ..."
                my_bar = st.progress(0, text=progress_text)

                for percent_complete in range(100):
                    time.sleep(0.01) # Giả vờ chạy để tạo hiệu ứng mượt
                    my_bar.progress(percent_complete + 1, text=progress_text)
                
                # Xử lý ảnh thật
                img_resized = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
                img_array = np.array(img_resized)
                img_batch = np.expand_dims(img_array, axis=0)
                img_pre = preprocess_input(img_batch.astype(np.float32))
                
                prediction = model.predict(img_pre)
                results = decode_predictions(prediction, top=3)[0]
                
                # Xóa thanh tiến trình
                my_bar.empty()
                
                # Hiển thị kết quả với hiệu ứng
                top_result = results[0]
                label = top_result[1].lower()
                score = top_result[2]
                
                # Logic Chó/Mèo và hiệu ứng
                found = False
                
                if 'dog' in label or 'terrier' in label or 'retriever' in label or 'husky' in label:
                    st.balloons() # 🎈 Bắn bóng bay
                    st.success(f"🐶 WOOF! ĐÂY LÀ **CHÓ**")
                    st.write(f"🏷️ Giống: *{top_result[1]}*")
                    st.metric(label="Độ chính xác", value=f"{score:.1%}", delta="Rất cao")
                    found = True
                    
                elif 'cat' in label or 'tabby' in label or 'tiger' in label:
                    st.snow() # ❄️ Tuyết rơi (lông mèo)
                    st.info(f"🐱 MEOW! ĐÂY LÀ **MÈO**")
                    st.write(f"🏷️ Giống: *{top_result[1]}*")
                    st.metric(label="Độ chính xác", value=f"{score:.1%}", delta="Rất cao")
                    found = True
                    
                else:
                    st.warning(f"🤔 Hơi khó nha, có thể là: **{top_result[1]}**")
                    st.progress(int(score*100))
    else:
        # Khi chưa up ảnh thì hiện cái hình cute
        st.info("👆 Hãy tải một bức ảnh lên để bắt đầu nhé!")