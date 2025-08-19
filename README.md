
# AI-Powered Resume Screener

## Project Description
This project is an AI-powered resume screener that classifies resumes into categories using Natural Language Processing (NLP) and Machine Learning. It uses a Flask web application for uploading resumes and displaying job category predictions.

## Features
- Resume Upload & Screening
- Job Category Prediction
- Flask Web Interface

## Installation
1. Clone the repository
2. Install dependencies using:
```
pip install -r requirements.txt
```
3. Run the Flask application:
```
python app.py
```

## Folder Structure
```
/AI_Resume_Screener
 ├── /static                   → CSS, images, and other assets
 ├── /templates                → HTML files for the web UI
 ├── app.py                    → Main Flask application
 ├── model.pkl                 → Saved ML model
 ├── vectorizer.pkl            → TF-IDF vectorizer
 ├── preprocess.py             → Data preprocessing script
 ├── train_model.py            → Model training script
 ├── requirements.txt          → Python dependencies
 ├── README.md                 → Project description
```

## Usage
1. Upload a resume via the web interface.
2. The model predicts the job category.
3. Displays the result along with job matches.
