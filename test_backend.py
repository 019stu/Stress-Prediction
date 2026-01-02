#!/usr/bin/env python
"""Test the backend API."""
import sys
from backend_client import BackendClient

def test_backend():
    """Test backend endpoints."""
    client = BackendClient("http://localhost:8000")
    
    print("=" * 60)
    print("Testing Backend API")
    print("=" * 60)
    
    # Test signup
    print("\n1️⃣  Testing signup...")
    try:
        result = client.signup(
            email="testuser@uni.edu",
            username="testuser999",
            password="TestPass123",
            first_name="Test",
            last_name="User"
        )
        print(f"   ✅ Signup successful: {result['username']}")
    except Exception as e:
        if "already registered" in str(e):
            print(f"   ℹ️  User already exists (OK for testing)")
        else:
            print(f"   ❌ Signup failed: {e}")
            return False
    
    # Test login
    print("\n2️⃣  Testing login...")
    try:
        result = client.login("testuser999", "TestPass123")
        print(f"   ✅ Login successful")
        print(f"   - User ID: {result['user_id']}")
        print(f"   - Username: {result['username']}")
        print(f"   - Token: {result['access_token'][:20]}...")
    except Exception as e:
        print(f"   ❌ Login failed: {e}")
        return False
    
    # Test predict
    print("\n3️⃣  Testing prediction...")
    try:
        features = {
            "anxiety_level": 7,
            "self_esteem": 10,
            "mental_health_history": 1,
            "depression": 5,
            "headache": 2,
            "blood_pressure": 2,
            "sleep_quality": 2,
            "breathing_problem": 1,
            "noise_level": 3,
            "living_conditions": 3,
            "safety": 4,
            "basic_needs": 4,
            "academic_performance": 3,
            "study_load": 4,
            "teacher_student_relationship": 3,
            "future_career_concerns": 5,
            "social_support": 3,
            "peer_pressure": 2,
            "extracurricular_activities": 3,
            "bullying": 1,
        }
        
        result = client.predict_stress(features)
        print(f"   ✅ Prediction successful")
        print(f"   - Prediction: {result['label']} (class {result['prediction']})")
        print(f"   - Confidence: {result['confidence']:.2%}")
        print(f"   - Assessment ID: {result['id']}")
    except Exception as e:
        print(f"   ❌ Prediction failed: {e}")
        return False
    
    # Test history
    print("\n4️⃣  Testing history...")
    try:
        history = client.get_history(limit=5)
        print(f"   ✅ History retrieved")
        print(f"   - Total assessments: {history['total_count']}")
        print(f"   - Returned: {len(history['assessments'])}")
        if history['latest_assessment']:
            latest = history['latest_assessment']
            print(f"   - Latest: {latest['label']} on {latest['timestamp']}")
    except Exception as e:
        print(f"   ❌ History failed: {e}")
        return False
    
    # Test latest
    print("\n5️⃣  Testing latest assessment...")
    try:
        latest = client.get_latest_assessment()
        print(f"   ✅ Latest retrieved")
        print(f"   - Label: {latest['label']}")
        print(f"   - Timestamp: {latest['timestamp']}")
    except Exception as e:
        print(f"   ❌ Latest failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)
    print("\n🎉 Backend is working perfectly!")
    print("\nNext steps:")
    print("1. Open http://localhost:8000/docs for API documentation")
    print("2. Integrate with Streamlit (see STREAMLIT_INTEGRATION.md)")
    print("3. Deploy to production")
    
    return True

if __name__ == "__main__":
    try:
        success = test_backend()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("\nMake sure the backend is running:")
        print("  python -m uvicorn backend.main:app --reload --port 8000")
        sys.exit(1)
