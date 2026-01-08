import streamlit as st
import torch
import torch.nn.functional as F
from src import config, model_loader, image_utils

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-title {
        font-size: 4.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 40px;
    }
    .uploaded-img {
        border-radius: 15px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f4c3;
        color: #33691e;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/628/628283.png", width=100)
    st.title("About the App")
    st.info(
        """
        This AI-powered application helps farmers and agronomists detect plant diseases early.
        
        **Model:** EfficientNet-B3
        **Accuracy:** 99.92%
        **Classes:** 38 Disease Types
        """
    )
    st.divider()
    st.write("Developed by **Abdo Ghazala**")
    st.caption("📧 abdoghazala20@gmail.com")

st.markdown('<h1 class="main-title">🌿 AI Plant Disease Detection</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Upload a leaf image to get an instant diagnosis powered by Deep Learning.</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    with col1:
        st.image(uploaded_file, caption="Uploaded Leaf", use_container_width=True)
    
    with col2:
        st.markdown("### 🔍 Analysis Results")
        with st.spinner("Processing image..."):
            try:
                input_tensor = image_utils.process_image(uploaded_file)
                model = model_loader.get_model()
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probabilities = F.softmax(output, dim=1)
                    confidence, predicted_class_idx = torch.max(probabilities, 1)
                
                predicted_class = config.CLASS_NAMES[predicted_class_idx.item()]
                confidence_score = confidence.item() * 100
                
                st.markdown(f'<div class="prediction-box">Result: {predicted_class}</div>', unsafe_allow_html=True)
                
                st.write("")
                st.progress(int(confidence_score))
                st.caption(f"Confidence Score: **{confidence_score:.2f}%**")
                
                if confidence_score > 80:
                    st.success("High confidence prediction.")
                elif confidence_score > 50:
                    st.warning("Moderate confidence. Please verify visually.")
                else:
                    st.error("Low confidence. The model is unsure.")
                    
            except Exception as e:
                st.error(f"Error processing image: {e}")

else:
    with col2:
        st.info("👈 Please upload an image from the left panel to start the diagnosis.")
        st.image("https://cdn-icons-png.flaticon.com/512/12603/12603769.png", width=200, caption="Waiting for input...")