# Hybrid CNN-LSTM Deep Learning Architecture: Vision & NLP Studio

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sohailahmed-bsrh-hybrid-cnn-lstm-architecture-app-l7c9yd.streamlit.app/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly%20Interactive-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

<div align="center">
  <img src="https://raw.githubusercontent.com/sohailahmed-bsrh/myportfolio/main/assets/images/thumbnail/cnn-vision-lstm-nlp.jpeg" width="850" alt="Hybrid CNN-LSTM Architecture Preview" style="border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,0.2);"/>
</div>

## System Overview
The **Hybrid CNN-LSTM Deep Learning Studio** is an educational and benchmarking research environment illustrating the synergy between Convolutional Neural Networks (CNN) for spatial feature extraction and Long Short-Term Memory (LSTM) recurrent networks for sequential temporal/NLP representation.

> **Live Production Dashboard:** [Open Deep Learning Studio](https://sohailahmed-bsrh-hybrid-cnn-lstm-architecture-app-l7c9yd.streamlit.app/)

---

## Dual-Modality Neural Architecture

```mermaid
flowchart TD
    subgraph Computer Vision Spatial Pipeline
        A[Input Image Tensor 28x28 / 64x64] --> B[Conv2D Layer 1 + ReLU]
        B --> C[MaxPool2D Subsampling]
        C --> D[Conv2D Layer 2 + ReLU]
        D --> E[Spatial Feature Map Vector]
    end
    subgraph Natural Language Sequential Pipeline
        F[Input Token Sequence] --> G[Word Embedding Matrix]
        G --> H[Bidirectional LSTM Layer 128 Hidden]
        H --> I[Temporal Context State Vector]
    end
    E --> J[Dense Latent Fusion Layer]
    I --> J
    J --> K[Softmax Multi-Class Prediction]
```

---

## Interactive Studio Modules

1. **CNN Vision Lab**:
   - Interactive convolutional kernel filter inspector (Sobel Edge, Sharpen, Ridge Detection).
   - Generates activation heatmaps and feature map channels from input image tensors.

2. **LSTM NLP Sentiment Engine**:
   - Token-level sequence simulator demonstrating recurrent cell gating: Forget gate ($f_t$), Input gate ($i_t$), Candidate state ($	ilde{C}_t$), and Output gate ($o_t$).

3. **Mathematical Topology Explainer**:
   - Mathematical formulas and dimension tracking across all intermediate tensor operations.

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
  <img src="https://avatars.githubusercontent.com/u/359389843?v=4" width="115" height="115" style="border-radius: 50%; border: 3px solid #EE4C2C;" alt="Sohail Ahmed"/>
  <br/>
  <h3>Sohail Ahmed</h3>
  <p><strong>AI Engineer | Machine Learning Specialist | Full-Stack AI Developer</strong></p>
  <p>Specialized in computer vision pipelines, deep neural architectures, and scalable machine learning systems.</p>

  <p>
    <a href="https://github.com/sohailahmed-bsrh" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-sohailahmed--bsrh-181717?style=flat-square&logo=github" alt="GitHub"/>
    </a>
    <a href="https://sohailahmed-bsrh.github.io/myportfolio/" target="_blank">
      <img src="https://img.shields.io/badge/Portfolio-Live%20Website-0284C7?style=flat-square&logo=google-chrome&logoColor=white" alt="Portfolio"/>
    </a>
    <a href="https://wa.me/923295619719" target="_blank">
      <img src="https://img.shields.io/badge/WhatsApp-%2B92%20329%205619719-25D366?style=flat-square&logo=whatsapp" alt="WhatsApp"/>
    </a>
    <a href="mailto:bsrh.tech@gmail.com">
      <img src="https://img.shields.io/badge/Email-bsrh.tech%40gmail.com-EA4335?style=flat-square&logo=gmail" alt="Email"/>
    </a>
  </p>
</div>

---

### License
This repository is licensed under the [MIT License](LICENSE) - free for educational, commercial, and research benchmarking.
