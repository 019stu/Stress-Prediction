"""SQLAlchemy database models."""
from sqlalchemy import Column, Integer, String, Float, JSON, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base

class User(Base):
    """User model."""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    first_name = Column(String, nullable=True)
    last_name = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    assessments = relationship("Assessment", back_populates="user", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<User(id={self.id}, email={self.email}, username={self.username})>"


class Assessment(Base):
    """Assessment result model."""
    __tablename__ = "assessments"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Prediction
    prediction = Column(Integer, nullable=False)  # 0=Low, 1=Moderate, 2=High
    label = Column(String, nullable=False)  # 'Low', 'Moderate', 'High'
    confidence = Column(Float, nullable=False)
    
    # Input features (stored as JSON)
    features = Column(JSON, nullable=False)
    
    # Explainability results (optional)
    counterfactuals = Column(JSON, nullable=True)
    interventions = Column(JSON, nullable=True)
    causal_insights = Column(JSON, nullable=True)
    
    # Relationship
    user = relationship("User", back_populates="assessments")
    
    def __repr__(self):
        return f"<Assessment(id={self.id}, user_id={self.user_id}, label={self.label}, ts={self.timestamp})>"
