# Hospital Billing Amount Prediction System  
Machine Learning + Flask Web App

---

## Overview  
A machine learning web application that predicts a hospital bill amount based on patient details, medical conditions, treatment type, insurance, and length of hospital stay.

This project demonstrates:
- Data preprocessing & cleaning  
- Feature engineering (including Length of Stay from dates)  
- Model training (Random Forest)  
- Flask deployment  
- Front-end + ML Integration  

---

## Features  
   Predict hospital bill from patient input  
   Clean, modern UI  
   Calculates Length-of-Stay automatically  
   One-Hot Encoding + Label Encoding  
   Flask backend with trained ML model  
   Well-structured ML pipeline  

---

## Machine Learning Details  

| Component | Detail |
|----------|--------|
| Model | Random Forest Regressor |
| Dataset | Healthcare Synthetic Data |
| Metrics | MAE, RMSE, R² |
| Feature Engineering | Date → Length_of_Stay, One-Hot Encoding |

---

## Model Performance  

| Metric | Score |
|--------|-------|
| MAE | ~11,700 |
| RMSE | ~13,600 |
| R² | ~0.08 |

> *Note: Hospital billing data contains high real-world variance; R² is naturally low for noisy financial datasets.*

---

## Tech Stack  

| Layer | Tools |
|------|------|
| Frontend | HTML, CSS (Bootstrap) |
| Backend | Flask |
| Machine Learning | Scikit-Learn, Pandas, Joblib |
| Deployment | Local Flask Server |

---

## Project Structure  

hospital-billing-pp/
│── app.py # Flask app
│── transforms.py # Custom preprocessing used before loading model
│── model.pkl # Trained ML model
│── requirements.txt # Dependencies
│── README.md # Project documentation
│── .gitignore # Ignore unnecessary files

├── templates/
│ └── index.html # Frontend HTML

├── screenshots/
│ ├── ui.png # Main UI screenshot
│ └── prediction.png # Model output screenshot


