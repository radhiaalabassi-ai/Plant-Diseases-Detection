# 🌿 AI-Based Plant Disease Detection System

**A State-of-the-Art Deep Learning solution for automated plant disease diagnosis, achieving 99.92% accuracy.**

### 🚀 Live Demo
Click the button below to access the deployed application on Streamlit Cloud:

👉 **[Launch Plant Disease Detector App](https://plant-diseases-detection-system.streamlit.app/)** 👈
---

## 📖 Table of Contents

- Overview  
- Dataset  
- Methodology & Architecture  
- Training Strategy  
- Performance & Results  
- Installation & Usage  
- Project Structure  

---

## 🔍 Overview

This project aims to assist farmers and agronomists in early pest detection by leveraging advanced **Computer Vision** techniques. We developed a robust system capable of identifying **38 different plant diseases (including healthy states)** from leaf images with near-perfect accuracy.

The system is deployed as a **user-friendly Streamlit Web Application**, allowing users to upload images and receive instant diagnoses with confidence scores.

---

## 📊 Dataset

We utilized the **New Plant Diseases Dataset (Augmented)**, a benchmark dataset in agricultural AI.

- **Total Images:** 87,000+  
- **Classes:** 38 (Disease & Healthy classes)
- 🔗 **Dataset Link:**
                      https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
  
### Preprocessing
- **Resizing:** 300×300 pixels (Optimal for EfficientNet-B3)  
- **Normalization:** ImageNet Mean & Std  
- **Augmentation:** Random Rotation, Flipping, and Zooming during training to prevent overfitting  

---

## 🧠 Methodology & Architecture

### Model Selection: EfficientNet-B3

We chose **EfficientNet-B3** over traditional architectures (like ResNet50) due to its superior **Compound Scaling** method. It balances network depth, width, and resolution, offering higher accuracy with fewer parameters, making it ideal for deployment.

### Key Technical Features
- **Transfer Learning:** Pre-trained on ImageNet  
- **Optimizer:** AdamW (Decoupled Weight Decay) for better generalization  
- **Regularization:** Dropout (0.3) and DropConnect to prevent overfitting  
- **Loss Function:** CrossEntropyLoss  

---

## 🚀 Training Strategy: Gradual Fine-Tuning

Instead of standard training, we implemented a sophisticated **3-Stage Gradual Fine-Tuning strategy** to maximize performance:

- **Phase 1 (Feature Extraction):**  
  Frozen backbone. Trained only the custom Classifier Head.  
  *(Goal: Adapt to domain)*

- **Phase 2 (Fine-Tuning Top Layers):**  
  Unfroze top 30% layers. Trained with a lower Learning Rate.  
  *(Goal: Learn complex disease patterns)*

- **Phase 3 (Full Unfreeze):**  
  Unfroze the entire network. Trained with an ultra-low Learning Rate (1e-5).  
  *(Goal: Perfect convergence)*

---

## 🏆 Performance & Results

The model achieved exceptional metrics on the held-out test set:

| Metric | Score | Description |
|------|------|------------|
| Validation Accuracy | 99.92% | Near-perfect classification |
| External Test Accuracy | 100% | Correctly predicted 33/33 raw external images |
| ROC AUC Score | 1.0000 | Perfect class separability |
| F1-Score | 1.00 | Perfect balance between Precision and Recall |

The model demonstrates robust generalization with **0% False Positives** on critical classes like **Tomato Early Blight**.

---

## 💻 Installation & Usage

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/Plant-Diseases-Detection.git
cd Plant-Diseases-Detection

python -m venv plant-ai
plant-ai\Scripts\activate

pip install -r requirements.txt

streamlit run main.py
```
---

## 📂 Project Structure

```text
Plant-Disease-Detection/
│
├── 📁 models/                  # Stores the trained PyTorch model (.pth)
│   └── plant_disease_efficientnet_b3.pth
│
├── 📁 notebooks/               # Jupyter Notebooks for training & experiments
│   └── Plant_Disease_Detection_Training.ipynb
│
├── 📁 reports/                 # Technical documentation & results
│
├── 📁 src/                     # Core Source Code
│   ├── __init__.py
│   ├── config.py               # Project configuration (Classes, Paths)
│   ├── image_utils.py          # Image preprocessing & transformation
│   └── model_loader.py         # Model architecture definition
│
├── .gitignore                  # Git ignore file
├── main.py                     # Streamlit Application Entry Point
├── requirements.txt            # Python Dependencies
└── README.md                   # Project Documentation
```
