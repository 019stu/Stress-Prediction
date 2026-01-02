"""Test predict endpoint to see error."""
import requests
import sys

# First signup/login
try:
    response = requests.post(
        "http://localhost:8000/auth/signup",
        json={
            "email": "test@example.com",
            "username": "testuser",
            "password": "testpass123"
        }
    )
    print(f"Signup: {response.status_code}")
except Exception as e:
    print(f"Signup error (ok if exists): {e}")

# Login
response = requests.post(
    "http://localhost:8000/auth/login",
    json={
        "username": "testuser",
        "password": "testpass123"
    }
)
print(f"Login: {response.status_code}")
if response.status_code != 200:
    print(f"Login error: {response.text}")
    sys.exit(1)
token = response.json()["access_token"]

# Try predict
features = {
    "anxiety_level": 14,
    "self_esteem": 20,
    "depression": 15,
    "sleep_quality": 2,
    "social_support": 1,
    "extracurricular_activities": 5,
    "academic_performance": 3,
    "study_load": 3,
    "future_career_concerns": 4,
}

try:
    response = requests.post(
        "http://localhost:8000/assessment/predict",
        headers={"Authorization": f"Bearer {token}"},
        json={"features": features},
        params={"include_explainability": True}
    )
    print(f"Predict: {response.status_code}")
    if response.status_code != 200:
        print(f"Error: {response.text}")
    else:
        print(f"Success: {response.json()}")
except Exception as e:
    print(f"Predict error: {e}")
    import traceback
    traceback.print_exc()
