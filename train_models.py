import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import re

# --- Load and prepare the datasets ---
# Assume you have your datasets (e.g., in CSV format)
# Placeholder data loading
# job_fit_data = pd.read_csv('job_fit_data.csv')
# salary_data = pd.read_csv('salary_data.csv')
# resume_data = pd.read_csv('resume_data.csv')
# candidate_data = pd.read_csv('candidate_data.csv')

# Since you don't have the files, let's create a minimal DataFrame for demonstration
job_fit_data = pd.DataFrame({
    'candidate_skills': ['Docker, Kubernetes, AWS', 'Python, SQL', 'Java, Spring, APIs'],
    'job_required_skills': ['Docker, Kubernetes', 'Python, SQL, AWS', 'Java, Spring, Microservices'],
    'degree': ['Masters', 'Bachelors', 'Masters'],
    'years_experience': [5, 3, 7],
    'is_fit': [1, 0, 1]  # 1 for fit, 0 for not fit
})

salary_data = pd.DataFrame({
    'years_experience': [5, 3, 7, 10],
    'role': ['Data Scientist', 'Frontend Developer', 'ML Engineer', 'Senior DevOps Engineer'],
    'degree': ['Masters', 'Bachelors', 'PhD', 'Masters'],
    'company_size': ['Large', 'Small', 'Large', 'Medium'],
    'location': ['Casablanca', 'Rabat', 'Casablanca', 'Marrakech'],
    'level': ['Senior', 'Junior', 'Senior', 'Senior'],
    'salary': [28500, 12000, 35000, 30000]
})

resume_data = pd.DataFrame({
    'resume_text': ['Extensive experience with Python and machine learning libraries like TensorFlow. Strong background in data analysis.',
                    'A skilled web developer with a portfolio of projects using HTML, CSS, and JavaScript.'],
    'job_description_text': ['We are looking for an ML Engineer with expertise in TensorFlow and deep learning.',
                             'Seeking a full-stack developer with experience in React and Node.js.'],
    'advance_to_interview': [1, 0] # 1 to advance, 0 to reject
})

candidate_data = pd.DataFrame({
    'experience_band': ['Senior', 'Junior', 'Mid'],
    'skills_coverage': [0.9, 0.4, 0.7], # 0-1 score
    'referral_flag': [1, 0, 0], # 1 for yes, 0 for no
    'english_level': ['Fluent', 'Basic', 'Fluent'],
    'location_match': [1, 0, 1], # 1 for match, 0 for no
    'priority': ['High', 'Low', 'Medium']
})


# --- 1. Job Fit Prediction Model (Logistic Regression) ---
def train_job_fit_model():
    print("Training Job Fit Model...")
    tfidf_vectorizer = TfidfVectorizer(tokenizer=lambda x: x.split(', '), token_pattern=None)
    
    # Combine skills text for TF-IDF
    X_skills = tfidf_vectorizer.fit_transform(job_fit_data['candidate_skills'])
    X_job = tfidf_vectorizer.transform(job_fit_data['job_required_skills'])
    
    X = np.hstack([X_skills.toarray(), X_job.toarray()])
    y = job_fit_data['is_fit']
    
    model = LogisticRegression(random_state=42)
    model.fit(X, y)
    
    joblib.dump(model, 'job_fit_model.joblib')
    joblib.dump(tfidf_vectorizer, 'job_fit_tfidf.joblib')
    print("Job Fit Model trained and saved.")

# --- 2. Salary Prediction Model (Linear Regression) ---
def train_salary_model():
    print("Training Salary Prediction Model...")
    numerical_features = ['years_experience']
    categorical_features = ['role', 'degree', 'company_size', 'location', 'level']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)])
    
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', LinearRegression())])
    
    X = salary_data.drop('salary', axis=1)
    y = salary_data['salary']
    
    model.fit(X, y)
    joblib.dump(model, 'salary_model.joblib')
    print("Salary Prediction Model trained and saved.")

# --- 3. Resume Screening Model (Neural Network) ---
def train_resume_model():
    print("Training Resume Screening Model...")
    # This is a simplified example. For a real model, you'd need a larger dataset
    # and more complex architecture.
    vectorizer = TfidfVectorizer(max_features=1000)
    X_text = resume_data['resume_text'] + ' ' + resume_data['job_description_text']
    X = vectorizer.fit_transform(X_text).toarray()
    y = resume_data['advance_to_interview']
    
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(X.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=10, verbose=0)
    
    model.save('resume_screening_model.h5')
    joblib.dump(vectorizer, 'resume_vectorizer.joblib')
    print("Resume Screening Model trained and saved.")

# --- 4. Candidate Priority Model (Random Forest Classifier) ---
def train_priority_model():
    print("Training Candidate Priority Model...")
    X = candidate_data.drop('priority', axis=1)
    y = candidate_data['priority']

    categorical_features = ['experience_band', 'english_level']
    numerical_features = ['skills_coverage', 'referral_flag', 'location_match']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)])
    
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', RandomForestClassifier(random_state=42))])
    
    model.fit(X, y)
    joblib.dump(model, 'candidate_priority_model.joblib')
    print("Candidate Priority Model trained and saved.")

if __name__ == '__main__':
    train_job_fit_model()
    train_salary_model()
    train_resume_model()
    train_priority_model()