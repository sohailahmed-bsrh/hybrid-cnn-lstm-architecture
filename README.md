# Hybrid CNN-LSTM Deep Learning Architecture: Vision & NLP Studio

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-hybrid-cnn-lstm-architecture-app-l7c9yd.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch & TF](https://img.shields.io/badge/Deep%20Learning-PyTorch%20%7C%20TensorFlow-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Production](https://img.shields.io/badge/Status-Production%20Live-brightgreen.svg)](https://sohailahmed-bsrh-hybrid-cnn-lstm-architecture-app-l7c9yd.streamlit.app/)

## Executive Overview
The **Hybrid CNN-LSTM Deep Learning Studio** is a dual-modality neural architecture testbench demonstrating the complementary strengths of Convolutional Neural Networks (CNN) for spatial feature extraction and Long Short-Term Memory (LSTM) recurrent networks for sequential temporal/linguistic modeling. Designed for deep learning researchers and students, it provides an interactive playground for exploring layer activations, hidden state gates, and end-to-end inference.

> **Live Production Application:** [Launch Deep Learning Studio](https://sohailahmed-bsrh-hybrid-cnn-lstm-architecture-app-l7c9yd.streamlit.app/)

---

## Architecture Topology

```mermaid
flowchart TD
    subgraph CNN Spatial Feature Extraction
        A[Image Input 28x28 / 224x224] --> B[Conv2D 32 Filters + ReLU]
        B --> C[MaxPool2D 2x2]
        C --> D[Conv2D 64 Filters + ReLU]
        D --> E[Global Average Pooling]
    end
    subgraph LSTM Sequential Processing
        F[Text Token Sequence] --> G[Embedding Layer]
        G --> H[Bidirectional LSTM Layer 128 Hidden]
        H --> I[Attention / Dense Classification]
    end
    E --> J[Dense Latent Projection]
    I --> J
    J --> K[Softmax Output / Classification]
```

---

## Core Modules & Capabilities

1. **CNN Vision Lab**:
   - Interactive filter kernel visualizer showing edge detection, blur, and sharpening feature maps.
   - Classification simulation with activation heatmap overlay.

2. **LSTM NLP Sentiment Engine**:
   - Real-time text input testing: Input custom customer feedback or clinical notes to inspect recurrent hidden state memory and classification sentiment confidence.

3. **Mathematical Topology Explainer**:
   - Interactive breakdown of Conv2D matrix dot-products, pooling dimensional reduction formulas, and LSTM Forget, Input, and Output gates ($f_t, i_t, o_t$).

---

## Local Deployment & Execution

```bash
git clone https://github.com/sohailahmed-bsrh/hybrid-cnn-lstm-architecture.git
cd hybrid-cnn-lstm-architecture
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Author & Engineering Profile

<div align="center">
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="120" height="120" style="border-radius: 50%; border: 3px solid #4F46E5; box-shadow: 0 4px 14px rgba(0,0,0,0.25);" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><b>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</b></p>
  <p><i>Building enterprise machine learning pipelines, predictive healthcare systems, and scalable full-stack AI applications.</i></p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=for-the-badge&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-FF4B4B?style=for-the-badge&logo=streamlit" alt="Portfolio"/>
    </a>
    <a href="https://linkedin.com" target="_blank">
      <img src="https://img.shields.io/badge/LinkedIn-Sohail%20Ahmed-0A66C2?style=for-the-badge&logo=linkedin" alt="LinkedIn"/>
    </a>
    <a href="https://kaggle.com" target="_blank">
      <img src="https://img.shields.io/badge/Kaggle-sohailahmed-20BEFF?style=for-the-badge&logo=kaggle" alt="Kaggle"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=for-the-badge&logo=gmail" alt="Email"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=for-the-badge&logo=whatsapp" alt="WhatsApp"/>
    </a>
  </p>
</div>

---

### License
This project is open-source under the [MIT License](LICENSE). Built for academic, industrial research, and clinical analytics benchmarks.
