# 🌊 INGRES Groundwater Research & Policy Portal

The **Institutional Ground Water Resource Estimation System (INGRES)** Analytical Portal is a professional-grade suite designed for scientists, policy researchers, and environmental analysts to monitor and predict groundwater trends in Tamil Nadu.

## 🚀 Key Features

### 1. 💬 Policy Assistant (Multilingual AI)
- **Context-Aware Analytics**: Powered by **Ollama (llama3.2)**, providing data-bound insights without hallucinations.
- **Automated Visualizations**: Automatically generates resource balance and sectoral usage charts based on district-specific queries.
- **Multilingual Support**: Interactive in **English, Tamil (தமிழ்), and Hindi (हिंदी)**.

### 2. 📊 Research Dashboard
- **Executive Metrics**: Snapshot of total recharge, extraction, and state-wide stress indices.
- **Geospatial Stress Analysis**: High-contrast visualization of the Top 10 most stressed districts.
- **Trend Projection**: Longitudinal analysis of Recharge vs. Extraction from 2021 to 2030.

### 3. 🔮 ML Prediction Engine
- **Ensemble Logic**: Uses a **Polynomial-Ridge Regression** pipeline (Degree 1-3) with L2 regularization.
- **Validated Accuracy**: Cross-validated (LOO-CV) to ensure stable extrapolation for the 2026-2030 horizon.
- **District-Specific Models**: Individualized trend modeling for all 38 Tamil Nadu districts.

### 4. 🔍 Data Transparency
- **Scientific Audit Logs**: Detailed cleaning and methodology reports accessible directly within the portal.
- **Methodology Documentation**: Transparent explanation of the ML pipeline and dataset provenance.

---

## 🛠️ Installation & Setup

### 1. Environment Setup
```bash
# Clone and enter directory
cd Ingres_Chatbot

# Initialize virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
```

### 2. Dependencies
```bash
pip install -r requirements.txt
```
*Note: Requires `openpyxl >= 3.1.5` for Excel parsing.*

### 3. AI Engine (Ollama)
1. Download Ollama from [ollama.ai](https://ollama.ai).
2. Launch terminal and run: `ollama pull llama3.2:1b` (or your preferred model).

---

## 📖 Usage Guide

Launch the portal via Streamlit:
```bash
streamlit run chatbot.py
```
Access the dashboard at `http://localhost:8501`.

### Example Research Queries
- *"What will be Chennai's groundwater status in 2030?"*
- *"Identify over-exploited districts in the 2025 dataset."*
- *"Show me the resource balance for Coimbatore."*
- *"வேலூர் மாவட்டத்தின் நிலத்தடி நீர் நிலை என்ன?"*

---

## 📂 Project Structure

- `chatbot.py`: Main Research Portal & UI logic.
- `ml_predictor.py`: Polynomial-Ridge Regression engine.
- `data/`: Master cleaned dataset (INGRES_TamilNadu_Cleaned_2020_2025.xlsx).
- `models/`: Persistent ML model weights/pickles.

---

**Institutional Ground Water Resource Estimation System | Tamil Nadu 2025**
© 2026 Powered by CGWB Analytics
