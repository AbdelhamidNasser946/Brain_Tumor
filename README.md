# 🧠 Brain Tumor Detection and Segmentation App

![App Screenshot](https://cdn-icons-png.flaticon.com/512/4149/4149678.png)  

![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)
![License](https://img.shields.io/badge/License-MIT-green)
![Python](https://img.shields.io/badge/Python-3.7%2B-blue)

*A Streamlit web application for brain tumor analysis using deep learning*
This repository contains a Jupyter notebooks that demonstrates the use of deep learning for brain tumor Detection and Segmentation using MRI scans.


The model is trained on a dataset of brain MRI scans and aims to assist in early detection of brain tumors using deep learning techniques.

## 📌 Overview 
This project combines two deep learning approaches to assist in brain tumor analysis from MRI scans:

### 🧠 Tumor Detection (Classification)

- A CNN-based model (ResNet50) trained to classify MRI images as:
   - With Tumor
   - Without Tumor
- Helps in early identification of the presence of a tumor.

### 🎯 Tumor Segmentation
- A U-Net-based model trained to precisely locate and outline the tumor region in the MRI scan.
- Outputs a segmentation mask that highlights the affected area for further analysis.

## 🛠️ Technologies & Libraries

- **Python** – Core programming language
- **TensorFlow/Keras** – Deep learning framework
- **NumPy** – Numerical operations
- **Pandas** – Data handling
- **Matplotlib & Seaborn** – Data visualization
- **OpenCV** – Image processing
- **Scikit-learn** – Model evaluation (e.g., confusion matrix)




## 📊 Training & Evaluation

- **Training/Validation Split**: 80%/20% for the Detection model
- **Data Augmentation**: Applied to increase robustness (rotation, zoom, flip)
- **Metrics**:
- Accuracy
- Loss
- Dice coefficient
- iou coefficient
- Confusion Matrix
- Classification Report


## 📈 Results

- **Accuracy**: varies based on training
- **Visualizations**:
- Training vs. Validation accuracy/loss curves
- Sample predictions with tumor highlighting
- Confusion matrix


## ✨ Features
- **Tumor Detection**: Classifies MRI scans as "Tumor" or "No Tumor"
- **Tumor Segmentation**: Generates pixel-wise masks highlighting tumor regions
- **User-Friendly Interface**: Simple three-page navigation with:
  - About/Instructions page
  - Detection page
  - Segmentation page
- **Confidence Metrics**: Shows prediction probabilities with visual indicators

## 📦 Dependencies
- streamlit
- tensorflow
- jupyter
- opencv-python
- matplotlib