"""Assessment routes."""
from fastapi import APIRouter, Depends, HTTPException, status, Header
from sqlalchemy.orm import Session
import sys
import os
import joblib
import pandas as pd
from typing import Optional

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from database import get_db
from models import User, Assessment
from schemas import AssessmentInput, AssessmentResponse, AssessmentHistoryResponse
from security import decode_token
from jose import JWTError
from config import settings

router = APIRouter(prefix="/assessment", tags=["assessment"])

# Load model (cache it)
_model = None
_explainability_mgr = None

def get_model():
    """Load model once."""
    global _model
    if _model is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "balanced_stress_model.pkl"
        )
        _model = joblib.load(model_path)
    return _model


def get_explainability_manager():
    """Load explainability manager once."""
    global _explainability_mgr
    if _explainability_mgr is None:
        try:
            parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            sys.path.insert(0, parent_dir)
            from explainability_manager import create_manager
            _explainability_mgr = create_manager()
        except Exception as e:
            print(f"[Backend] Explainability unavailable: {e}")
            _explainability_mgr = None
    return _explainability_mgr


def get_current_user(authorization: str = Header(None), db: Session = Depends(get_db)) -> User:
    """Extract user from Bearer token."""
    if not authorization or not authorization.startswith("Bearer "):
        print(f"DEBUG: Authorization header = {authorization}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header"
        )
    
    token = authorization.split(" ")[1]
    
    try:
        payload = decode_token(token)
        user_id = payload.get("user_id")
    except JWTError as e:
        print(f"DEBUG: Token decode failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token"
        )
    
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    return user


@router.post("/predict", response_model=AssessmentResponse)
def predict_stress(
    assessment: AssessmentInput,
    include_explainability: bool = True,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Predict stress level and save assessment."""
    try:
        # Get feature names
        feature_names = [
            "anxiety_level", "self_esteem", "mental_health_history", "depression",
            "headache", "blood_pressure", "sleep_quality", "breathing_problem",
            "noise_level", "living_conditions", "safety", "basic_needs",
            "academic_performance", "study_load", "teacher_student_relationship",
            "future_career_concerns", "social_support", "peer_pressure",
            "extracurricular_activities", "bullying",
        ]
        
        # Prepare data
        feature_dict = {f: assessment.features.get(f, 3) for f in feature_names}
        df = pd.DataFrame([feature_dict], columns=feature_names)
        
        # Load model
        model = get_model()
        
        # Predict
        prediction = int(model.predict(df)[0])
        confidence = float(model.predict_proba(df)[0][prediction])
        
        # Map label
        label_map = {0: "Low", 1: "Moderate", 2: "High"}
        label = label_map.get(prediction, "Unknown")
        
        # Get explainability (optional)
        counterfactuals = None
        interventions = None
        causal_insights = None
        
        if include_explainability:
            try:
                mgr = get_explainability_manager()
                if mgr:
                    explanation = mgr.explain_instance(
                        df,
                        student_id=f"user_{current_user.id}",
                        save_results=False,
                    )
                    counterfactuals = explanation.get("counterfactuals")
                    interventions = explanation.get("interventions")
                    causal_insights = explanation.get("causal_insights")
            except Exception as e:
                print(f"[Backend] Explainability failed: {e}")
        
        # Save to database
        db_assessment = Assessment(
            user_id=current_user.id,
            prediction=prediction,
            label=label,
            confidence=confidence,
            features=feature_dict,
            counterfactuals=counterfactuals,
            interventions=interventions,
            causal_insights=causal_insights,
        )
        
        db.add(db_assessment)
        db.commit()
        db.refresh(db_assessment)
        
        return db_assessment
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@router.get("/history", response_model=AssessmentHistoryResponse)
def get_assessment_history(
    limit: int = 10,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get assessment history for current user."""
    assessments = db.query(Assessment).filter(
        Assessment.user_id == current_user.id
    ).order_by(Assessment.timestamp.desc()).offset(offset).limit(limit).all()
    
    total_count = db.query(Assessment).filter(
        Assessment.user_id == current_user.id
    ).count()
    
    latest = db.query(Assessment).filter(
        Assessment.user_id == current_user.id
    ).order_by(Assessment.timestamp.desc()).first()
    
    return {
        "assessments": assessments,
        "total_count": total_count,
        "latest_assessment": latest,
    }


@router.get("/latest", response_model=AssessmentResponse)
def get_latest_assessment(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get latest assessment for current user."""
    assessment = db.query(Assessment).filter(
        Assessment.user_id == current_user.id
    ).order_by(Assessment.timestamp.desc()).first()
    
    if not assessment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No assessments found"
        )
    
    return assessment
