"""Backend API client for Streamlit."""
import requests
import json
from typing import Optional, Dict, Any
from datetime import datetime

class BackendClient:
    """Client for communicating with the backend API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.token: Optional[str] = None
        self.user_id: Optional[int] = None
        self.username: Optional[str] = None
    
    def signup(self, email: str, username: str, password: str, first_name: Optional[str] = None, last_name: Optional[str] = None) -> Dict[str, Any]:
        """Register a new user."""
        response = requests.post(
            f"{self.base_url}/auth/signup",
            json={
                "email": email,
                "username": username,
                "password": password,
                "first_name": first_name,
                "last_name": last_name,
            }
        )
        response.raise_for_status()
        return response.json()
    
    def login(self, username: str, password: str) -> Dict[str, Any]:
        """Authenticate user and get token."""
        response = requests.post(
            f"{self.base_url}/auth/login",
            json={
                "username": username,
                "password": password,
            }
        )
        response.raise_for_status()
        data = response.json()
        
        # Store token and user info
        self.token = data["access_token"]
        self.user_id = data["user_id"]
        self.username = data["username"]
        
        return data
    
    def get_headers(self) -> Dict[str, str]:
        """Get authorization headers."""
        if not self.token:
            raise RuntimeError("Not authenticated. Call login() first.")
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
    
    def predict_stress(self, features: Dict[str, float], include_explainability: bool = True) -> Dict[str, Any]:
        """Submit assessment and get prediction."""
        response = requests.post(
            f"{self.base_url}/assessment/predict",
            headers=self.get_headers(),
            json={
                "features": features,
            },
            params={
                "include_explainability": include_explainability,
            }
        )
        response.raise_for_status()
        return response.json()
    
    def get_history(self, limit: int = 10, offset: int = 0) -> Dict[str, Any]:
        """Get assessment history."""
        response = requests.get(
            f"{self.base_url}/assessment/history",
            headers=self.get_headers(),
            params={
                "limit": limit,
                "offset": offset,
            }
        )
        response.raise_for_status()
        return response.json()
    
    def get_latest_assessment(self) -> Dict[str, Any]:
        """Get latest assessment."""
        response = requests.get(
            f"{self.base_url}/assessment/latest",
            headers=self.get_headers(),
        )
        response.raise_for_status()
        return response.json()
    
    def logout(self):
        """Logout (clear local token)."""
        self.token = None
        self.user_id = None
        self.username = None
