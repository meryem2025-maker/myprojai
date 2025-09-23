
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import tensorflow as tf
import numpy as np
import pandas as pd
import re

# Top-level tokenizer function for TF-IDF (needed for joblib.load)
def split_skills(x):
    return x.split(', ')

app = Flask(__name__)
CORS(app)

# --- Load the trained models and preprocessors ---
salary_model = joblib.load('salary_model.joblib')
job_fit_model = joblib.load('job_fit_model.joblib')
job_fit_tfidf = joblib.load('job_fit_tfidf.joblib')
resume_screening_model = tf.keras.models.load_model('resume_screening_model.h5')
resume_vectorizer = joblib.load('resume_vectorizer.joblib')
candidate_priority_model = joblib.load('candidate_priority_model.joblib')

# --- API Endpoints ---

@app.route('/api/salary/predict', methods=['POST'])
def predict_salary():
    try:
        data = request.json
        df = pd.DataFrame([data])
        predicted_salary = salary_model.predict(df)[0]
        return jsonify({"predicted_salary": round(predicted_salary, 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/job_fit/predict', methods=['POST'])
def predict_job_fit():
    try:
        data = request.json
        candidate_skills = data.get('candidate_skills', '')
        job_required_skills = data.get('job_required_skills', '')

        # Preprocess skills using the loaded TF-IDF vectorizer
        X_skills = job_fit_tfidf.transform([candidate_skills])
        X_job = job_fit_tfidf.transform([job_required_skills])
        
        X = np.hstack([X_skills.toarray(), X_job.toarray()])
        
        probability = job_fit_model.predict_proba(X)[0][1]
        decision = "Good Fit" if probability > 0.5 else "Not a Good Fit"
        
        return jsonify({"probability_score": probability, "decision": decision})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/resume_screen/predict', methods=['POST'])
def predict_resume_screen():
    try:
        data = request.json
        resume_text = data.get('resume_text', '')
        job_description_text = data.get('job_description_text', '')
        
        text_input = resume_text + ' ' + job_description_text
        X = resume_vectorizer.transform([text_input]).toarray()
        
        probability = resume_screening_model.predict(X)[0][0]
        decision = "Advance to Interview" if probability > 0.5 else "Do not advance"
        
        return jsonify({"advancement_probability": probability, "decision": decision})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/candidate_priority/predict', methods=['POST'])
def predict_candidate_priority():
    try:
        data = request.json
        df = pd.DataFrame([data])
        priority = candidate_priority_model.predict(df)[0]
        probability = np.max(candidate_priority_model.predict_proba(df))
        return jsonify({"priority_level": priority, "confidence": probability})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(port=8000, debug=True)