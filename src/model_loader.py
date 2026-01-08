import torch
import timm
import streamlit as st
from . import config

@st.cache_resource
def get_model():
    model = timm.create_model(
        'efficientnet_b3',
        pretrained=False,
        num_classes=len(config.CLASS_NAMES)
    )
    
    checkpoint = torch.load(config.MODEL_PATH, map_location=torch.device('cpu'))
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(config.DEVICE)
    model.eval()
    
    return model