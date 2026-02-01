import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
import os

# Sayfa başlığı ve tasarımı
st.set_page_config(page_title="Halı Saha AI Analiz", layout="wide")
st.title("⚽ Halı Saha Yapay Zeka Analiz Paneli")
st.sidebar.header("Ayarlar")

# Modeli yükle (Önbelleğe alıyoruz ki her seferinde tekrar yüklenmesin)
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

# Video Yükleme Alanı
uploaded_file = st.sidebar.file_uploader("Maç Videosunu Yükle", type=['mp4', 'mov', 'avi'])

if uploaded_file is not None:
    # Geçici bir dosya oluşturup videoyu buraya kaydediyoruz
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    
    cap = cv2.VideoCapture(tfile.name)
    st_frame = st.empty() # Videonun oynatılacağı alan
    
    st.info("Yapay zeka analizi başladı... Lütfen bekleyiniz.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Yapay Zeka Analizi (Her kare için)
        results = model.track(frame, persist=True)
        
        # Sonuçları görselleştir
        annotated_frame = results[0].plot()
        
        # OpenCV formatını (BGR) Streamlit formatına (RGB) çevir
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Ekrana bas
        st_frame.image(annotated_frame, channels="RGB", use_container_width=True)

    st.success("Analiz Tamamlandı! İstatistikler hazırlandı.")
    cap.release()
