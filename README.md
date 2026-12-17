# 🩺 Glucose Prediction Web App

AI-powered blood glucose forecasting for Type 1 Diabetes using Machine Learning and Gemini API.

## 📋 Overview

This web application predicts blood glucose levels 60 minutes after a meal by combining:
- **Trained ML Model**: Feed-forward neural network trained on glucose data
- **Gemini API**: Extracts nutritional information from natural language food descriptions
- **SHAP Explanations**: Provides interpretable AI explanations for predictions

## 🏗️ Project Structure

```
glucose/
├── data/
│   ├── raw/              # Raw data files (meals.json, etc.)
│   ├── processed/        # Processed/cleaned data
│   └── datasets/         # Training and test datasets (CSV files)
│
├── models/
│   └── trained/          # Trained model files (.pkl)
│       ├── glucose_ffnn_model_public.pkl
│       ├── minmax_scaler_public.pkl
│       └── ...
│
├── scripts/              # Data processing and training scripts
│   ├── train_model.py
│   ├── test_model.py
│   ├── generate_dataset.py
│   └── ...
│
├── docs/                 # Documentation and research papers
│   ├── *.pdf
│   ├── *.txt
│   └── *.png
│
├── services/             # Backend services
│   ├── gemini_service.py    # Gemini API integration
│   └── model_service.py     # ML model service
│
├── models/               # Pydantic schemas
│   └── schemas.py
│
├── static/               # Frontend files
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── main.py              # FastAPI application
├── config.py            # Configuration management
├── .env                 # Environment variables (create from .env.example)
├── .env.example         # Environment variables template
├── requirements.txt     # Python dependencies (original ML project)
└── requirements-api.txt # FastAPI dependencies
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))
- Trained model files (should be in `models/trained/`)

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd c:\Users\ABY\Desktop\project\glucose
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements-api.txt
   ```

4. **Set up environment variables**
   
   Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   copy .env.example .env
   ```
   
   Edit `.env` and add your API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

5. **Run the application**
   ```bash
   python main.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn main:app --reload
   ```

6. **Open your browser**
   
   Navigate to: `http://localhost:8000`

## 💻 Usage

### Web Interface

1. **Enter Food Description**: Describe your meal in natural language
   - Example: "2 slices of pepperoni pizza with a side salad"

2. **Provide Glucose Data**:
   - Current blood glucose level
   - Last 6 readings (30, 25, 20, 15, 10, 5 minutes ago)

3. **Enter Insulin Information**:
   - Bolus insulin dose
   - Active insulin on board

4. **Get Prediction**:
   - Predicted glucose at 60 minutes
   - Risk level indicator
   - Top contributing factors (SHAP values)
   - Nutritional breakdown
   - Natural language explanation

### API Endpoints

#### Health Check
```bash
GET /api/health
```

#### Analyze Food
```bash
POST /api/analyze-food
Content-Type: application/json

{
  "food_description": "grilled chicken with rice"
}
```

#### Predict Glucose
```bash
POST /api/predict
Content-Type: application/json

{
  "food_description": "2 slices of pizza",
  "current_glucose": 115,
  "glucose_history": [100, 102, 105, 108, 110, 112],
  "bolus_insulin": 2.0,
  "active_insulin": 0.5
}
```

## 🔧 Configuration

Edit `.env` file to customize:

```env
# Gemini API
GEMINI_API_KEY=your_key_here

# Model paths (relative to project root)
MODEL_PATH=models/trained/glucose_ffnn_model_public.pkl
SCALER_PATH=models/trained/minmax_scaler_public.pkl

# Server settings
HOST=0.0.0.0
PORT=8000
```

## 📊 Training Your Own Model

To train a new model with your data:

1. **Prepare your dataset** in `data/datasets/`

2. **Run the training script**:
   ```bash
   python scripts/train_model.py
   ```

3. **Test the model**:
   ```bash
   python scripts/test_model.py
   ```

4. **Update model paths** in `.env` if needed

## 🧪 Testing

### Test Model Loading
```bash
python -c "from services.model_service import ModelService; ms = ModelService(); print('✓ Model loaded')"
```

### Test Gemini API
```bash
python -c "from services.gemini_service import GeminiService; import asyncio; gs = GeminiService(); print(asyncio.run(gs.analyze_food('apple')))"
```

### Test Full Prediction
```bash
curl -X POST http://localhost:8000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"food_description\":\"pizza\",\"current_glucose\":115,\"glucose_history\":[100,102,105,108,110,112],\"bolus_insulin\":2.0,\"active_insulin\":0.5}"
```

## 🎨 Features

### Backend
- ✅ FastAPI web framework
- ✅ Gemini API integration for nutritional analysis
- ✅ ML model inference with SHAP explanations
- ✅ Pydantic validation
- ✅ CORS support
- ✅ Error handling

### Frontend
- ✅ Modern, responsive UI
- ✅ Dark theme with glassmorphism
- ✅ Real-time form validation
- ✅ Loading states
- ✅ Error handling
- ✅ Smooth animations
- ✅ Mobile-friendly

## ⚠️ Important Notes

- **Medical Disclaimer**: This tool is for educational purposes only. Always consult with your healthcare provider for medical decisions.
- **API Costs**: Gemini API usage may incur costs depending on your plan
- **Model Accuracy**: Predictions are based on the training data and may not be accurate for all scenarios

## 📚 Research

This project is based on research in glucose forecasting for Type 1 Diabetes. See `docs/` folder for research papers and documentation.

## 🛠️ Tech Stack

- **Backend**: FastAPI, Python 3.8+
- **ML**: scikit-learn, SHAP, NumPy, Pandas
- **API**: Gemini API (gemini-3-flash-preview)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Styling**: Custom CSS with glassmorphism and gradients

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Support

For questions or issues, please open an issue on the project repository.

---

**Built with ❤️ for better diabetes management**

<!-- openbot-details -->
## Detailed overview

- **Main language:** Python
- **Key dependencies:** ﻿cloudpickle, colorama, contourpy, cycler, fonttools, joblib, kiwisolver, llvmlite, matplotlib, numba, numpy, packaging
- **Last updated:** 2026-05-31
- **License:** no license file yet

### Project structure

- `.gitignore`
- `__pycache__/`
- `config.py`
- `data/`
- `docs/`
- `main.py`
- `models/`
- `new/`
- `old/`
- `requirements-api.txt`
- `requirements.txt`
- `results/`
- `scratch/`
- `scripts/`
- `services/`
- `static/`

### Getting started

```bash
pip install -r requirements.txt
```
