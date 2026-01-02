"""Backend configuration."""
import os
from datetime import timedelta

class Settings:
    """Application settings."""
    # Database
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "sqlite:///./stress_predictor.db"
    )
    
    # JWT
    SECRET_KEY = os.getenv(
        "SECRET_KEY",
        "your-secret-key-change-in-production-12345"
    )
    ALGORITHM = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES = 60
    
    # API
    API_TITLE = "Student Mental Health Predictor Backend"
    API_VERSION = "1.0.0"
    API_DESCRIPTION = "Backend API for stress prediction, user auth, and assessment history"
    
    # CORS
    ALLOWED_ORIGINS = [
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:8501",  # Streamlit
        "http://localhost:8000",  # Backend
        "http://127.0.0.1:8501",
    ]

    def __init__(self):
        # Allow overriding origins via env var (comma-separated)
        raw_origins = os.getenv("ALLOWED_ORIGINS")
        if raw_origins:
            self.ALLOWED_ORIGINS = [
                origin.strip()
                for origin in raw_origins.split(",")
                if origin.strip()
            ]

settings = Settings()
