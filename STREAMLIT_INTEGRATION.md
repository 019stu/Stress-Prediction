# Streamlit + Backend Integration Guide

## Quick Start

The backend is running at **http://localhost:8000** with your stress predictor.

### Option 1: Minimal Integration (Add Login Page)

Add this **before** your main Streamlit app in `app.py`:

```python
import streamlit as st
from backend_client import BackendClient

# Initialize client
if "backend_client" not in st.session_state:
    st.session_state.backend_client = BackendClient("http://localhost:8000")

# ============================================================================
# LOGIN / SIGNUP PAGE
# ============================================================================
if not st.session_state.backend_client.token:
    st.title("🎓 Student Mental Health Predictor")
    
    auth_tab, signup_tab = st.tabs(["Login", "Sign Up"])
    
    with auth_tab:
        st.subheader("Login")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        
        if st.button("Login", use_container_width=True):
            try:
                client = st.session_state.backend_client
                result = client.login(username, password)
                st.success(f"✅ Logged in as {result['username']}")
                st.rerun()
            except Exception as e:
                st.error(f"Login failed: {str(e)}")
    
    with signup_tab:
        st.subheader("Create Account")
        email = st.text_input("Email", key="signup_email")
        username = st.text_input("Username", key="signup_username")
        password = st.text_input("Password", type="password", key="signup_password")
        first_name = st.text_input("First Name (optional)", key="signup_first_name")
        last_name = st.text_input("Last Name (optional)", key="signup_last_name")
        
        if st.button("Create Account", use_container_width=True):
            try:
                client = st.session_state.backend_client
                result = client.signup(email, username, password, first_name, last_name)
                st.success("✅ Account created! Please login.")
            except Exception as e:
                st.error(f"Signup failed: {str(e)}")
    
    st.stop()

# ============================================================================
# LOGGED IN - SHOW MAIN APP
# ============================================================================
st.sidebar.write(f"👤 **{st.session_state.backend_client.username}**")
if st.sidebar.button("Logout"):
    st.session_state.backend_client.logout()
    st.rerun()

# ... rest of your app code (Assessment, Chatbot, etc.) ...
```

### Option 2: Full Integration (Save Assessments to Backend)

Replace your assessment submission with:

```python
# In Assessment Tab
if submit:
    data = {f: 3 for f in feature_names}
    data.update({
        "anxiety_level": anxiety,
        "self_esteem": self_esteem,
        # ... other features
    })
    
    # Send to backend
    try:
        client = st.session_state.backend_client
        result = client.predict_stress(
            features=data,
            include_explainability=True
        )
        
        # Store in session
        st.session_state.last_result = {
            "timestamp": result["timestamp"],
            "prediction": result["prediction"],
            "label": result["label"],
            "confidence": result["confidence"],
            "inputs": result["features"],
            "counterfactuals": result.get("counterfactuals"),
            "interventions": result.get("interventions"),
        }
        
        st.success("✅ Assessment saved!")
        
    except Exception as e:
        st.error(f"Error saving assessment: {str(e)}")
```

### Option 3: Load History from Backend

Replace history tab with:

```python
# In History Tab
with tab_history:
    st.header("Your History")
    
    try:
        client = st.session_state.backend_client
        history_data = client.get_history(limit=20)
        
        if history_data["assessments"]:
            assessments = history_data["assessments"]
            hist_df = pd.DataFrame([
                {
                    "timestamp": a["timestamp"],
                    "prediction": a["prediction"],
                    "label": a["label"],
                    "confidence": a["confidence"],
                }
                for a in assessments
            ])
            
            st.metric("Total Assessments", history_data["total_count"])
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.info("No assessments yet. Run an assessment to get started!")
            
    except Exception as e:
        st.error(f"Error loading history: {str(e)}")
```

---

## Testing the API

### Using Python (CLI)
```bash
python -c "
from backend_client import BackendClient

client = BackendClient()
token = client.login('testuser', 'password')
print('Login successful!')
print(client.predict_stress({'anxiety_level': 7, 'self_esteem': 10, ...}))
"
```

### Using cURL
```bash
# Login
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"testuser","password":"password"}' | jq -r .access_token)

# Predict
curl -X POST http://localhost:8000/assessment/predict \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"features":{"anxiety_level":7,...}}'
```

### Using Interactive Docs
Visit **http://localhost:8000/docs** in your browser.

---

## Features Now Available

✅ **User Authentication**
- Signup with email, username, password
- Login with JWT tokens
- Logout and session management

✅ **Persistent Data**
- All assessments saved to database
- Searchable history per user
- No more lost data on Streamlit reruns

✅ **API Endpoints**
- `/auth/signup` - Register
- `/auth/login` - Authenticate
- `/assessment/predict` - Run & save assessment
- `/assessment/history` - Get all assessments
- `/assessment/latest` - Get most recent

✅ **Security**
- Passwords hashed with bcrypt
- JWT tokens (60 min expiration)
- CORS protection
- User isolation (each sees only their data)

---

## Troubleshooting

### Backend won't start
```bash
# Check if port 8000 is free
netstat -an | findstr 8000

# Use different port
python -m uvicorn backend.main:app --port 8001
```

### Login fails with "Invalid username or password"
- Make sure you signed up first in the Sign Up tab
- Check username/password spelling
- Backend should show the user in the database

### CORS errors
- Ensure backend has `http://localhost:8501` in `ALLOWED_ORIGINS`
- Check `backend/config.py`

### "ConnectionRefusedError: [Errno 10061]"
- Backend is not running
- Start with: `python -m uvicorn backend.main:app --reload --port 8000`

---

## Next Steps

1. ✅ Backend running
2. ✅ Can login/signup
3. ⏳ Integrate Streamlit with one of the options above
4. ⏳ Test end-to-end workflow
5. ⏳ Deploy to production (Render, Railway, etc.)

---

**Questions? Check BACKEND_SETUP.md for more details! 🚀**
