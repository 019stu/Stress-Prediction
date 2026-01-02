# Backend Setup & Login System

## Overview
This backend adds **user authentication**, **persistent data storage**, and **API endpoints** to the stress prediction system.

### Architecture
```
┌─────────────────────────────────────────────────┐
│      Streamlit Frontend (app.py)                │
│  - Login/Signup UI                              │
│  - Assessment form → backend API                │
│  - History view from database                   │
└────────────────┬────────────────────────────────┘
                 │ HTTP/JSON
                 ▼
┌─────────────────────────────────────────────────┐
│      FastAPI Backend (backend/main.py)          │
│  - JWT Authentication                           │
│  - /auth/signup, /auth/login                    │
│  - /assessment/predict, /assessment/history     │
│  - Model & Explainability integration           │
└────────────────┬────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────┐
│      SQLite Database                            │
│  - Users table                                  │
│  - Assessments table (with explainability)      │
└─────────────────────────────────────────────────┘
```

## Files Created

### Backend Structure
```
backend/
├── main.py                 # FastAPI app entry point
├── config.py              # Configuration (JWT, database URL, CORS)
├── database.py            # SQLAlchemy setup & session management
├── models.py              # User & Assessment models
├── schemas.py             # Pydantic request/response schemas
├── security.py            # Password hashing & JWT handling
└── routes/
    ├── __init__.py
    ├── auth.py            # /auth/signup, /auth/login endpoints
    └── assessment.py      # /assessment/predict, /assessment/history

backend_client.py          # Python client for Streamlit → API
requirements_backend.txt   # Backend dependencies
```

---

## Installation & Running

### 1. Install Backend Dependencies
```bash
pip install -r requirements_backend.txt
```

### 2. Start the Backend Server
```bash
cd backend
python main.py
```

**Expected output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Visit **http://localhost:8000/docs** to see interactive API documentation.

### 3. Update Streamlit to Use Backend (Optional)
See **STREAMLIT_INTEGRATION.md** for how to integrate login with `app.py`.

---

## API Endpoints

### Authentication

**POST /auth/signup**
```json
{
  "email": "student@university.edu",
  "username": "student123",
  "password": "SecurePassword123",
  "first_name": "John",
  "last_name": "Doe"
}
```
**Response:** User object + success message

---

**POST /auth/login**
```json
{
  "username": "student123",
  "password": "SecurePassword123"
}
```
**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "user_id": 1,
  "username": "student123"
}
```

---

### Assessment

**POST /assessment/predict**
- **Headers:** `Authorization: Bearer <token>`
- **Query params:** `include_explainability=true` (optional)
- **Body:** 
```json
{
  "features": {
    "anxiety_level": 7,
    "self_esteem": 10,
    "depression": 5,
    "sleep_quality": 2,
    ...
  }
}
```
**Response:** Assessment object with prediction, confidence, and explainability (if requested)

---

**GET /assessment/history?limit=10&offset=0**
- **Headers:** `Authorization: Bearer <token>`

**Response:**
```json
{
  "assessments": [...],
  "total_count": 25,
  "latest_assessment": {...}
}
```

---

**GET /assessment/latest**
- **Headers:** `Authorization: Bearer <token>`

**Response:** Latest assessment object

---

## Database Schema

### Users Table
```sql
CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  email VARCHAR UNIQUE NOT NULL,
  username VARCHAR UNIQUE NOT NULL,
  hashed_password VARCHAR NOT NULL,
  first_name VARCHAR,
  last_name VARCHAR,
  created_at DATETIME DEFAULT now(),
  updated_at DATETIME DEFAULT now(),
  is_active BOOLEAN DEFAULT TRUE
);
```

### Assessments Table
```sql
CREATE TABLE assessments (
  id INTEGER PRIMARY KEY,
  user_id INTEGER FOREIGN KEY,
  timestamp DATETIME DEFAULT now(),
  prediction INTEGER NOT NULL,      -- 0=Low, 1=Moderate, 2=High
  label VARCHAR NOT NULL,
  confidence FLOAT NOT NULL,
  features JSON NOT NULL,            -- All input features
  counterfactuals JSON,              -- DiCE explanations
  interventions JSON,                -- Personalized actions
  causal_insights JSON               -- Causal paths
);
```

---

## Security

### JWT Tokens
- **Algorithm:** HS256
- **Expiration:** 60 minutes (configurable in `config.py`)
- **Secret Key:** Set `SECRET_KEY` environment variable for production

### Password Security
- **Hashing:** bcrypt with salt
- **Never stored in plain text**

### CORS
- Allows requests from Streamlit, frontend, and localhost
- Configure `ALLOWED_ORIGINS` in `config.py`

---

## Usage from Streamlit

### Example: Login & Predict
```python
from backend_client import BackendClient

client = BackendClient("http://localhost:8000")

# Login
token_data = client.login("student123", "password")
print(f"Logged in as: {token_data['username']}")

# Predict
result = client.predict_stress({
    "anxiety_level": 7,
    "self_esteem": 10,
    # ... other features
})
print(f"Prediction: {result['label']} (confidence: {result['confidence']})")

# Get history
history = client.get_history(limit=5)
print(f"Total assessments: {history['total_count']}")

# Logout
client.logout()
```

---

## Testing

### Using cURL
```bash
# Signup
curl -X POST http://localhost:8000/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"email":"test@uni.edu","username":"testuser","password":"TestPass123"}'

# Login
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"testuser","password":"TestPass123"}'

# Predict (replace TOKEN with actual token)
curl -X POST http://localhost:8000/assessment/predict \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"features":{"anxiety_level":7,"self_esteem":10,...}}'
```

### Using Interactive Docs
Visit **http://localhost:8000/docs** in your browser for Swagger UI with "Try it out" buttons.

---

## Troubleshooting

### "Port 8000 already in use"
```bash
# Use a different port
uvicorn main:app --port 8001
```

### "database.db locked"
SQLite doesn't support concurrent writes. For production, use PostgreSQL:
```python
# In config.py
DATABASE_URL = "postgresql://user:password@localhost/stress_db"
```

### "Token expired"
Tokens expire after 60 minutes. User must login again.

### CORS errors
Add Streamlit port to `ALLOWED_ORIGINS` in `config.py`.

---

## Next Steps

1. ✅ Backend created and running
2. ⏳ Integrate Streamlit login UI (see STREAMLIT_INTEGRATION.md)
3. ⏳ Deploy to cloud (Render, Heroku, AWS, etc.)
4. ⏳ Use PostgreSQL for production database
5. ⏳ Add email verification
6. ⏳ Add password reset flow

---

## Configuration

Edit `backend/config.py` to customize:
```python
settings.DATABASE_URL = "sqlite:///./stress_predictor.db"
settings.SECRET_KEY = "your-secret-key"
settings.ACCESS_TOKEN_EXPIRE_MINUTES = 60
settings.ALLOWED_ORIGINS = [...]
```

---

**Happy predicting! 🚀**
