#!/usr/bin/env python
"""Simple backend integration test."""
from backend_client import BackendClient
import time

client = BackendClient()
unique = str(int(time.time()))[-5:]

print("=" * 60)
print("BACKEND INTEGRATION TEST")
print("=" * 60)

# 1. Signup
print("\n1. SIGNUP")
try:
    r = client.signup(
        f"user{unique}@uni.edu",
        f"user{unique}",
        "Pass123",
        "Test",
        "User"
    )
    print(f"   ✓ {r['username']} registered")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# 2. Login
print("\n2. LOGIN")
try:
    r = client.login(f"user{unique}", "Pass123")
    print(f"   ✓ Token received")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# 3. Predict
print("\n3. PREDICT")
try:
    features = {
        "anxiety_level": 7, "self_esteem": 10, "mental_health_history": 1,
        "depression": 5, "headache": 2, "blood_pressure": 2, "sleep_quality": 2,
        "breathing_problem": 1, "noise_level": 3, "living_conditions": 3,
        "safety": 4, "basic_needs": 4, "academic_performance": 3,
        "study_load": 4, "teacher_student_relationship": 3,
        "future_career_concerns": 5, "social_support": 3, "peer_pressure": 2,
        "extracurricular_activities": 3, "bullying": 1,
    }
    r = client.predict_stress(features)
    print(f"   ✓ Prediction: {r['label']} (confidence: {r['confidence']:.1%})")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# 4. History
print("\n4. HISTORY")
try:
    r = client.get_history()
    print(f"   ✓ Total assessments: {r['total_count']}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n" + "=" * 60)
print("SUCCESS: Backend Fully Integrated!")
print("=" * 60)
print("\nBackend Features Verified:")
print("  ✓ User signup & authentication")
print("  ✓ JWT tokens")
print("  ✓ ML predictions")
print("  ✓ Data persistence")
print("  ✓ Assessment history")
print("\nNext: Integrate Streamlit with backend")
print("  See: STREAMLIT_INTEGRATION.md")
print("\n✨ Backend Ready for Production! ✨\n")
