"""Pydantic schemas for request/response validation."""
from pydantic import BaseModel, EmailStr
from datetime import datetime
from typing import Optional, Dict, Any, List

# ============================================================================
# Auth Schemas
# ============================================================================
class UserCreate(BaseModel):
    """Schema for user registration."""
    email: EmailStr
    username: str
    password: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None


class UserLogin(BaseModel):
    """Schema for user login."""
    username: str
    password: str


class Token(BaseModel):
    """JWT token response."""
    access_token: str
    token_type: str
    user_id: int
    username: str


class UserResponse(BaseModel):
    """User response (no password)."""
    id: int
    email: str
    username: str
    first_name: Optional[str]
    last_name: Optional[str]
    created_at: datetime
    is_active: bool
    
    class Config:
        from_attributes = True


# ============================================================================
# Assessment Schemas
# ============================================================================
class AssessmentInput(BaseModel):
    """Schema for assessment submission."""
    features: Dict[str, float]  # Feature name -> value
    

class AssessmentResponse(BaseModel):
    """Assessment response with prediction."""
    id: int
    user_id: int
    timestamp: datetime
    prediction: int
    label: str
    confidence: float
    features: Dict[str, Any]
    counterfactuals: Optional[Dict[str, Any]] = None
    interventions: Optional[Dict[str, Any]] = None
    causal_insights: Optional[Dict[str, Any]] = None
    
    class Config:
        from_attributes = True


class AssessmentWithExplainability(AssessmentInput):
    """Assessment with explainability results."""
    include_counterfactuals: bool = True
    include_causal: bool = True
    include_interventions: bool = True


# ============================================================================
# History Schemas
# ============================================================================
class AssessmentHistoryResponse(BaseModel):
    """List of assessments for a user."""
    assessments: List[AssessmentResponse]
    total_count: int
    latest_assessment: Optional[AssessmentResponse] = None


# ============================================================================
# Error Response
# ============================================================================
class ErrorResponse(BaseModel):
    """Error response."""
    detail: str
    error_code: str = "ERROR"
