from pymongo import MongoClient
import json
import os

# Create dummy data for demonstration
candidates = [
    {"candidate_id": "CAND001", "name": "Ahmed El Mansouri", "current_role": "DevOps Engineer", "years_experience": 6.5, "skills": "Docker, Kubernetes, AWS, Linux", "degree": "Masters"},
    {"candidate_id": "CAND002", "name": "Fatima Zahra", "current_role": "Data Scientist", "years_experience": 5, "skills": "Python, SQL, Machine Learning", "degree": "Masters"},
    {"candidate_id": "CAND003", "name": "Yassine Bakkali", "current_role": "Frontend Developer", "years_experience": 3, "skills": "JavaScript, React, CSS, HTML", "degree": "Bachelors"}
]

jobs = [
    {"job_id": "JOB001", "title": "Senior DevOps Engineer", "company": "TechCorp Morocco", "location": "Casablanca", "required_skills": "Docker, Kubernetes, AWS, Linux"},
    {"job_id": "JOB002", "title": "ML Engineer", "company": "Innovate AI", "location": "Casablanca", "required_skills": "Python, TensorFlow, Deep Learning"},
    {"job_id": "JOB003", "title": "Full Stack Developer", "company": "Digital Solutions", "location": "Rabat", "required_skills": "JavaScript, React, Node.js"}
]

def load_data_to_mongo():
    try:
        client = MongoClient('mongodb://localhost:27017/')
        db = client['hr_automation_db']
        
        # Drop existing collections to start fresh
        db.candidates.drop()
        db.jobs.drop()
        
        # Insert data
        db.candidates.insert_many(candidates)
        db.jobs.insert_many(jobs)
        
        print("Data loaded successfully into MongoDB.")
    except Exception as e:
        print(f"Error loading data: {e}")

if __name__ == '__main__':
    load_data_to_mongo()