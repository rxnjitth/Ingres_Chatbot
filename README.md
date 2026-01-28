# 🌊 INGRES Virtual Assistant

AI-powered chatbot for Tamil Nadu groundwater data analysis with ML-based future predictions (2026-2030).

## Features

- 💬 **Natural Language Interface** - Ask questions in English, Tamil, or Hindi
- 🤖 **LLM Integration** - Powered by Ollama (llama3.2) for conversational responses
- 📊 **38 Districts Coverage** - Complete Tamil Nadu groundwater data (2025)
- 🔮 **ML Predictions** - 5-year future forecasts using ensemble models (90%+ accuracy)
- 📈 **Interactive Visualizations** - Charts for category distribution, extraction stages
- 🌐 **Multilingual Support** - English, Tamil (தமிழ்), Hindi (हिंदी)
- 📥 **Data Download** - Export datasets (CSV/Excel) for policy makers and scientists

## Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd Ingres_Chatbot
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install Ollama** (for LLM)
- Download from: https://ollama.ai
- Pull model: `ollama pull llama3.2`

## Usage

Run the Streamlit app:
```bash
streamlit run chatbot.py
```

The app will open in your browser at `http://localhost:8501`

## Example Queries

- "What is the groundwater status of Chennai?"
- "Which districts are over-exploited?"
- "Predict groundwater levels for Coimbatore in 2030"
- "Show me the overall summary"
- "வேலூர் மாவட்டத்தின் நிலத்தடி நீர் நிலை என்ன?" (Tamil)

## Tech Stack

- **Frontend**: Streamlit
- **ML Models**: Scikit-learn (Random Forest, Gradient Boosting, Polynomial Regression)
- **LLM**: Ollama (llama3.2)
- **Translation**: deep_translator
- **Visualization**: Plotly
- **Data**: Pandas

## Project Structure

```
Ingres_Chatbot/
├── chatbot.py              # Main Streamlit app
├── ml_predictor.py         # ML prediction engine
├── requirements.txt        # Dependencies
├── cleaned_data/           # 2025 groundwater data
├── data/                   # Historical data (2021-2025)
└── models/                 # Trained ML models
```

## Data Sources

- Central Ground Water Board (CGWB)
- INGRES 2025 - Tamil Nadu

## License

© 2025 INGRES Virtual Assistant

---
**Powered by CGWB INGRES 2025**
