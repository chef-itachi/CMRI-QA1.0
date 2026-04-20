---
title: CMRI QA1.0
emoji: 🫀
colorFrom: blue
colorTo: red
sdk: docker
pinned: false
---

# CMRI-QA 1.0: Cardiac MRI Segmentation Analysis 🫀

A Deep Learning-based Cardiac MRI Segmentation system designed to automate the diagnosis and analysis of cardiac structures. Built with **PyTorch** and a custom **U-Net** architecture.

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-blue)](https://huggingface.co/spaces/chef-itachi/CMRI-QA-App)
[![Python](https://img.shields.io/badge/Python-3.10-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

## 🚀 Live Demo
You can try the live application here: **[Hugging Face Space: CMRI-QA-App](https://huggingface.co/spaces/chef-itachi/CMRI-QA-App)**

---

## 🏗️ Technical Architecture

This system uses a advanced 2D U-Net architecture optimized for medical imaging. The pipeline includes professional-grade preprocessing normally found in clinical research:

1.  **ROI-Based Normalization**: Instead of global scaling, the system identifies the cardiac region and performs z-score normalization based on local intensities.
2.  **Log-Gabor Edge Enhancement**: Enhances myocardial boundaries using frequency-domain filtering to improve segmentation accuracy in low-contrast scans.
3.  **Automatic Metrics**: Computes Left Ventricle (LV), Right Ventricle (RV), and Myocardium (MYO) area ratios and clinical indicators (Heuristic estimates).

## 🛠️ Technology Stack

-   **Backend**: Flask (Python)
-   **Deep Learning**: PyTorch (U-Net)
-   **Image Processing**: NumPy, PIL, Nibabel (NIfTI support)
-   **Frontend**: Professional Glassmorphic UI with CSS Grids
-   **Deployment**: Docker & Hugging Face Spaces

## 💻 How to Run Locally

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/chef-itachi/CMRI-QA1.0.git
    cd CMRI-QA1.0
    ```
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Start the Server**:
    ```bash
    python app.py
    ```
    Access the UI at `http://localhost:5000`.

---
*Note: This tool is intended for research and educational purposes only. It is not a certified medical device.*
