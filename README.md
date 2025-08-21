# Breast Cancer Prediction Model

This project implements a machine learning model to predict whether a breast mass is **malignant** or **benign** using the Wisconsin Breast Cancer dataset. It features a FastAPI backend for serving predictions and a web interface for user input.

## 🩺 Breast Cancer Prediction

![Breast Cancer Prediction](images/cancer.png)

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Selected Features](#selected-features)
- [Model Performance](#model-performance)
- [Visualizations](#visualizations)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Usage](#usage)
- [Deployment to Render](#deployment-to-render)
- [Deployed Interface](#deployed-interface)
- [Contributing](#contributing)
- [License](#license)

## Overview
The model uses a Random Forest Classifier trained on features highly correlated with the diagnosis (> 0.7). The FastAPI backend provides endpoints (`/features`, `/predict`), and the web interface (`index.html`) allows users to input feature values and view predictions. Exploratory data analysis (EDA) generates visualizations to understand feature distributions and correlations.

## Features
- **Data Processing**: Loads and preprocesses the Wisconsin Breast Cancer dataset (`data.csv`).
- **Feature Selection**: Selects features with correlation > 0.7 to `diagnosis` using `feature_selection.py`.
- **Model Training**: Trains a Random Forest Classifier with high accuracy (`train_evaluate_model.py`).
- **API**: FastAPI endpoints for retrieving feature names and making predictions.
- **Web Interface**: HTML form for entering feature values and viewing results.
- **Visualizations**: EDA plots (histograms, boxplots, correlation heatmap) saved in `graph/`.
- **Deployment**: Instructions for deploying to Render for online access.

## Selected Features
The model uses the following features, selected for high correlation (> 0.7) with `diagnosis`:
- `radius_mean`
- `perimeter_mean`
- `area_mean`
- `concave_points_mean`
- `radius_worst`
- `perimeter_worst`
- `area_worst`
- `concave_points_worst`

## Model Performance
The Random Forest Classifier was trained and evaluated with the following test set metrics:
- **Accuracy**: 94.74%
- **Precision**: 95.12%
- **Recall**: 90.70%
- **F1 Score**: 92.86%
- **ROC AUC**: 99.26%

## Visualizations
The `eda.py` script generates the following plots in the `graph/` directory:
- **Diagnosis Distribution**: Shows the proportion of benign (62.74%) and malignant (37.26%) cases.
  ![Diagnosis Distribution](graph/diagnosis_distribution.png)
- **Correlation Heatmap**: Correlations between features and diagnosis.
  ![Correlation Heatmap](graph/correlation_heatmap.png)

## Project Structure
```
breast_cancer_app/
├── src/
│   ├── static/
│   │   └── index.html           # Web interface
│   ├── app.py                   # FastAPI backend
│   ├── log.py                   # Logging utility
│   ├── feature_selection.py     # Feature selection script
│   ├── train_evaluate_model.py  # Model training script
│   ├── eda.py                   # Exploratory data analysis
├── models/
│   ├── scaler.pkl               # Saved scaler
│   ├── RandomForestClassifier.pkl  # Saved model
├── data/
│   ├── raw_data/
│   │   └── data.csv             # Raw dataset
│   ├── processed_data/
│   │   ├── processed_data.csv   # Processed dataset
│   │   ├── selected_features.csv  # Selected features
├── graph/
│   ├── diagnosis_distribution.png  # Diagnosis distribution plot
│   ├── mean_features_histograms.png  # Feature histograms
│   ├── mean_features_boxplots.png  # Boxplots by diagnosis
│   ├── correlation_heatmap.png   # Correlation heatmap
├── requirements.txt             # Python dependencies
├── README.md                    # This file
```

## Setup Instructions
1. **Clone the Repository**:
   ```bash
   git clone <your-repo-url>
   cd breast_cancer_app
   ```

2. **Create a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # macOS/Linux
   venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Data and Model**:
   - Run data processing and feature selection:
     ```bash
     cd src
     python3 eda.py
     python3 feature_selection.py
     ```
   - Train the model and save it:
     ```bash
     python3 train_evaluate_model.py
     ```

5. **Run the FastAPI Server**:
   ```bash
   python3 app.py
   ```
   - The server runs at `http://127.0.0.1:8000`.

## Usage
1. **Local Testing**:
   - Open `http://127.0.0.1:8000` in a browser.
   - Enter feature values in the form and click "Predict".
   - **Sample Malignant Input**:
     ```json
     {
       "radius_mean": 17.99,
       "perimeter_mean": 122.8,
       "area_mean": 1001.0,
       "concave_points_mean": 0.1471,
       "radius_worst": 25.38,
       "perimeter_worst": 184.6,
       "area_worst": 2019.0,
       "concave_points_worst": 0.2654
     }
     ```
   - **Sample Benign Input**:
     ```json
     {
       "radius_mean": 13.54,
       "perimeter_mean": 87.46,
       "area_mean": 566.3,
       "concave_points_mean": 0.053,
       "radius_worst": 14.97,
       "perimeter_worst": 97.03,
       "area_worst": 687.3,
       "concave_points_worst": 0.115
     }
     ```
   - Verify feature names:
     ```bash
     curl http://127.0.0.1:8000/features
     ```
   - Test predictions via curl:
     ```bash
     curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"features": {"radius_mean": 17.99, "perimeter_mean": 122.8, "area_mean": 1001.0, "concave_points_mean": 0.1471, "radius_worst": 25.38, "perimeter_worst": 184.6, "area_worst": 2019.0, "concave_points_worst": 0.2654}}'
     ```

2. **Troubleshooting**:
   - If `/features` fails, ensure `scaler.pkl` includes `feature_names_in_`:
     - Update `src/train_evaluate_model.py`:
       ```python
       def save_model_and_scaler(model, scaler, model_name, feature_names):
           try:
               os.makedirs(MODELS_PATH, exist_ok=True)
               model_path = os.path.join(MODELS_PATH, f"{model_name}.pkl")
               scaler_path = os.path.join(MODELS_PATH, 'scaler.pkl')
               scaler.feature_names_in_ = feature_names
               with open(model_path, 'wb') as f:
                   pickle.dump(model, f)
               with open(scaler_path, 'wb') as f:
                   pickle.dump(scaler, f)
               logger.info(f"Saved model to {model_path} and scaler to {scaler_path}")
           except Exception as e:
               logger.error(f"Error saving model or scaler: {e}")
               raise
       ```
     - Update `main`:
       ```python
       save_model_and_scaler(best_model, scaler, best_model.__class__.__name__, X_train.columns)
       ```
     - Rerun:
       ```bash
       python3 train_evaluate_model.py
       python3 app.py
       ```

## Deployment to Render
1. **Push to GitHub**:
   - Commit all files:
     ```bash
     git add .
     git commit -m "Initial commit"
     git push origin main
     ```

2. **Update `index.html`**:
   - Change `API_URL` in `src/static/index.html` to the Render URL (e.g., `const API_URL = 'https://your-app.onrender.com'`).
   - Commit:
     ```bash
     git add src/static/index.html
     git commit -m "Update API_URL"
     git push
     ```

3. **Deploy on Render**:
   - Sign up at [render.com](https://render.com) with GitHub.
   - Create a "Web Service" and connect your repository.
   - Configure:
     - **Root Directory**: `breast_cancer_app`
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
     - **Environment**: Python 3.
   - Deploy and access the URL.

## Deployed Interface
  - Here is the deployed breast cancer prediction application running:
![Deployed Web Interface](images/Screenshot%202025-08-21%20at%2012.01.59 PM.png)
## 🔹 Prediction Example – Malignant Case
  - When the input corresponds to malignant features:
![Deployed Web Interface](images/Screenshot%202025-08-21%20at%2011.55.12 AM.png)
## 🔹 Prediction Example – Benign Case
  - When the input corresponds to benign features:

![Deployed Web Interface](images/Screenshot%202025-08-21%20at%2011.56.03 AM.png)


## Contributing
Contributions are welcome! Please:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature-branch`).
3. Commit changes (`git commit -m "Add feature"`).
4. Push to the branch (`git push origin feature-branch`).
5. Open a pull request.

## License
This project is licensed under the MIT License.