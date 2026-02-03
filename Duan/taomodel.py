import tensorflow as tf
import os

def cai_dat_ban_dau():
    print("⏳ Đang tải 'não' AI về (MobileNetV2)...")
    
    # Tải model MobileNetV2
    model = tf.keras.applications.MobileNetV2(weights='imagenet')
    
    # LƯU DẠNG .KERAS (Chuẩn mới nhất, không lỗi, nhẹ, chạy nhanh)
    model.save('chomeo.keras')
    
    print("✅ ĐÃ XONG! File 'chomeo.keras' đã nằm trong thư mục.")

if __name__ == "__main__":
    cai_dat_ban_dau()