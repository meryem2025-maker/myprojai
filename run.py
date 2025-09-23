import os
import requests
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables for API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --- Define the tools ---
# These functions interact with your Flask API and MongoDB
def get_candidate(candidate_id: str):
    """Get information for a specific candidate from the database."""
    # This would query your MongoDB
    print(f"Searching for candidate: {candidate_id}...")
    # Placeholder response
    if candidate_id == "CAND001":
        return {"id": "CAND001", "name": "Ahmed El Mansouri", "role": "DevOps Engineer"}
    return None

def get_job(job_id: str):
    """Get information for a specific job from the database."""
    # This would query your MongoDB
    print(f"Searching for job: {job_id}...")
    # Placeholder response
    if job_id == "JOB001":
        return {"id": "JOB001", "title": "Senior DevOps Engineer", "location": "Casablanca"}
    return None

def check_job_fit(candidate_skills: str, job_required_skills: str):
    """Check if a candidate's skills are a good fit for a job using the ML model."""
    response = requests.post(
        'http://localhost:8000/api/job_fit/predict',
        json={"candidate_skills": candidate_skills, "job_required_skills": job_required_skills}
    )
    return response.json()

def predict_salary(years_experience, role, degree, company_size, location, level):
    """Predict a competitive salary for a role using the ML model."""
    response = requests.post(
        'http://localhost:8000/api/salary/predict',
        json={"years_experience": years_experience, "role": role, "degree": degree, "company_size": company_size, "location": location, "level": level}
    )
    return response.json()

# ... (Add other tools for resume screening, priority, etc.)

# --- Main conversational loop ---
def main():
    print("Welcome to the HR AI Assistant. Ask me anything!")
    while True:
        user_question = input("You: ")
        if user_question.lower() in ["exit", "quit"]:
            break

        messages = [{"role": "user", "content": user_question}]
        tools = [
            {"type": "function", "function": {"name": "get_candidate", "parameters": {"type": "object", "properties": {"candidate_id": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "get_job", "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "check_job_fit", "parameters": {"type": "object", "properties": {"candidate_skills": {"type": "string"}, "job_required_skills": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "predict_salary", "parameters": {"type": "object", "properties": {"years_experience": {"type": "number"}, "role": {"type": "string"}, "degree": {"type": "string"}, "company_size": {"type": "string"}, "location": {"type": "string"}, "level": {"type": "string"}}}}}
            # ... (Add other tools here)
        ]
        
        # Send the query to GPT-4
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=messages
        )

        tool_call = response.choices[0].message.tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = eval(tool_call.function.arguments) # Be cautious with eval, or use a safer alternative

        # Execute the selected tool
        if tool_name == "check_job_fit":
            result = check_job_fit(**tool_args)
            print(f"AI: Based on the analysis, the candidate is a {result['decision']} for the job with a probability of {result['probability_score']:.2f}.")
        elif tool_name == "predict_salary":
            result = predict_salary(**tool_args)
            print(f"AI: The predicted salary for that role is {result['predicted_salary']} MAD.")
        # ... (Handle other tool outputs)

if __name__ == '__main__':
    main()