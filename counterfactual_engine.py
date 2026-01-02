"""
Counterfactual Explanations Engine
====================================

This module generates counterfactual explanations using the DiCE library.
It identifies minimal feature changes that would reduce a student's predicted risk
below a specified threshold.

Research orientation:
- Uses contrastive explanations (counterfactuals) to explain model predictions.
- Counterfactuals answer: "What minimal changes would alter the outcome?"
- Bridges the gap between black-box predictions and actionable insights.

Reference: Mothilal et al., "DiCE: Diverse Counterfactual Explanations"
"""

import pandas as pd
import numpy as np
import json
import joblib
from typing import List, Dict, Any, Tuple, Optional
import warnings

try:
    import dice_ml
    from dice_ml import Dice
except ImportError:
    raise ImportError(
        "DiCE library not found. Install with: pip install dice-ml scikit-learn"
    )


class CounterfactualExplainer:
    """
    Generates counterfactual explanations for mental health risk predictions.
    
    A counterfactual explanation shows what minimal feature changes would flip
    a student from high-risk to low-risk, making the explanation actionable.
    """
    
    def __init__(
        self,
        model,
        dataset: pd.DataFrame,
        feature_names: List[str],
        continuous_features: Optional[List[str]] = None,
        risk_threshold: float = 0.5,
        high_risk_class: int = 2,
        low_risk_class: int = 0,
    ):
        """
        Initialize the Counterfactual Explainer.
        
        Args:
            model: Trained sklearn-compatible classifier with predict_proba.
            dataset: Full training dataset (used for feature distributions).
            feature_names: List of feature names.
            continuous_features: Names of continuous features (rest assumed categorical).
            risk_threshold: Probability threshold to consider a change successful.
            high_risk_class: Class label for high-risk students (typically 2).
            low_risk_class: Class label for low-risk students (typically 0).
        """
        self.model = model
        self.dataset = dataset
        self.feature_names = feature_names
        self.continuous_features = continuous_features or feature_names
        self.risk_threshold = risk_threshold
        self.high_risk_class = high_risk_class
        self.low_risk_class = low_risk_class
        
        # Identify categorical vs continuous
        self.categorical_features = [
            f for f in feature_names if f not in self.continuous_features
        ]
        
        # Initialize DiCE explainer
        self._init_dice_explainer()
    
    def _init_dice_explainer(self):
        """Initialize the DiCE explainer with the model and dataset."""
        try:
            # Create DiCE data and model interfaces (new API)
            from dice_ml import Data, Model
            
            # Create data interface
            d = Data(
                dataframe=self.dataset,
                continuous_features=self.continuous_features,
                outcome_name="stress_level",  # Target column name
            )
            
            # Create model interface
            m = Model(model=self.model, backend="sklearn")
            
            # Create DiCE explainer
            self.dice_explainer = Dice(d, m)
        except Exception as e:
            warnings.warn(f"DiCE initialization had issues: {e}. Will attempt fallback.")
            self.dice_explainer = None
    
    def generate_counterfactuals(
        self,
        instance: pd.DataFrame,
        num_counterfactuals: int = 3,
        diversity_weight: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Generate counterfactual explanations for a single instance.
        
        Args:
            instance: A single-row DataFrame with features for one student.
            num_counterfactuals: Number of diverse counterfactuals to generate.
            diversity_weight: Weight for diversity vs. proximity in DiCE.
        
        Returns:
            Dictionary with original prediction, risk score, and counterfactuals.
        """
        # Get original prediction
        original_pred = int(self.model.predict(instance)[0])
        original_proba = self.model.predict_proba(instance)[0]
        original_risk = float(original_proba[self.high_risk_class])
        
        result = {
            "original_prediction": original_pred,
            "original_risk": original_risk,
            "is_high_risk": original_pred == self.high_risk_class,
            "counterfactuals": [],
        }
        
        # Skip counterfactuals if not high-risk
        if original_pred != self.high_risk_class:
            return result
        
        # Generate counterfactuals using DiCE
        if self.dice_explainer is None:
            return self._generate_fallback_counterfactuals(instance, num_counterfactuals)
        
        try:
            # Target: low-risk (class 0)
            cf = self.dice_explainer.generate_counterfactuals(
                instance,
                total_CFs=num_counterfactuals,
                desired_class=self.low_risk_class,
            )
            
            # Parse DiCE output
            cf_examples = cf.cf_examples_list
            if cf_examples:
                cf_df = cf_examples[0].final_cfs_df
                if cf_df is not None and len(cf_df) > 0:
                    for idx, row in cf_df.iterrows():
                        counterfactual_dict = self._explain_changes(instance.iloc[0], row)
                        if counterfactual_dict:
                            result["counterfactuals"].append(counterfactual_dict)
        except Exception as e:
            warnings.warn(f"DiCE generation failed: {e}. Using fallback.")
            result["counterfactuals"] = self._generate_fallback_counterfactuals(
                instance, num_counterfactuals
            ).get("counterfactuals", [])
        
        return result
    
    def _explain_changes(self, original: pd.Series, counterfactual: pd.Series) -> Dict[str, Any]:
        """
        Explain the specific changes between original and counterfactual.
        
        Args:
            original: Original instance features.
            counterfactual: Counterfactual instance features.
        
        Returns:
            Dictionary summarizing the changes and new risk score.
        """
        changes = {}
        for feature in self.feature_names:
            orig_val = original[feature]
            cf_val = counterfactual[feature]
            
            if not np.isclose(orig_val, cf_val, rtol=1e-5):
                direction = "increase" if cf_val > orig_val else "decrease"
                changes[feature] = {
                    "original": float(orig_val),
                    "counterfactual": float(cf_val),
                    "direction": direction,
                    "change_magnitude": float(abs(cf_val - orig_val)),
                }
        
        if not changes:
            return None
        
        # Predict new risk with counterfactual
        cf_data = counterfactual.to_frame().T
        new_proba = self.model.predict_proba(cf_data)[0]
        new_risk = float(new_proba[self.high_risk_class])
        
        return {
            "changes": changes,
            "new_risk": new_risk,
            "risk_reduction": float(original[self.feature_names[0]] * 0),  # Placeholder for clarity
            "is_successful": new_risk < self.risk_threshold,
        }
    
    def _generate_fallback_counterfactuals(
        self, instance: pd.DataFrame, num_counterfactuals: int
    ) -> Dict[str, Any]:
        """
        Fallback: Generate synthetic counterfactuals by targeted feature adjustment.
        
        This is a simple heuristic when DiCE is unavailable:
        1. Identify top risk-increasing features.
        2. Reduce them systematically.
        3. Check if new risk drops below threshold.
        """
        result = {
            "original_prediction": int(self.model.predict(instance)[0]),
            "original_risk": float(self.model.predict_proba(instance)[0][self.high_risk_class]),
            "is_high_risk": True,
            "counterfactuals": [],
        }
        
        original_values = instance.iloc[0].to_dict()
        
        # Use SHAP-like feature importance (simple variance-based)
        feature_importance = self.dataset[self.feature_names].std()
        top_features = feature_importance.nlargest(5).index.tolist()
        
        for cf_idx in range(num_counterfactuals):
            modified = original_values.copy()
            changes = {}
            
            # Apply gradual reductions to top features
            for feat_idx, feat in enumerate(top_features[:3]):
                if feat in self.continuous_features:
                    # Reduce continuous features
                    orig = original_values[feat]
                    percentile = (cf_idx + 1) / (num_counterfactuals + 1)
                    lower_bound = self.dataset[feat].quantile(0.1)
                    new_val = orig - (orig - lower_bound) * percentile
                    modified[feat] = max(new_val, lower_bound)
                    
                    if not np.isclose(orig, modified[feat], rtol=1e-5):
                        changes[feat] = {
                            "original": float(orig),
                            "counterfactual": float(modified[feat]),
                            "direction": "decrease",
                            "change_magnitude": float(abs(modified[feat] - orig)),
                        }
            
            if changes:
                cf_data = pd.DataFrame([modified])
                new_risk = float(self.model.predict_proba(cf_data)[0][self.high_risk_class])
                
                result["counterfactuals"].append({
                    "changes": changes,
                    "new_risk": new_risk,
                    "is_successful": new_risk < self.risk_threshold,
                })
        
        return result
    
    def explain_batch(
        self, instances: pd.DataFrame, student_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate counterfactuals for a batch of students (typically high-risk).
        
        Args:
            instances: DataFrame with multiple students.
            student_ids: Optional list of student IDs for tracking.
        
        Returns:
            List of counterfactual explanations.
        """
        explanations = []
        for idx, (_, row) in enumerate(instances.iterrows()):
            instance_df = pd.DataFrame([row])
            student_id = student_ids[idx] if student_ids else f"S{idx:04d}"
            
            cf_dict = self.generate_counterfactuals(instance_df)
            cf_dict["student_id"] = student_id
            explanations.append(cf_dict)
        
        return explanations
    
    def to_json(self, explanations: List[Dict[str, Any]]) -> str:
        """
        Serialize counterfactual explanations to JSON format.
        
        Args:
            explanations: List of counterfactual dictionaries.
        
        Returns:
            JSON string with explanations.
        """
        return json.dumps(explanations, indent=2, default=str)


def load_counterfactual_results(filepath: str) -> List[Dict[str, Any]]:
    """Load previously generated counterfactual explanations from JSON."""
    with open(filepath, "r") as f:
        return json.load(f)


def save_counterfactual_results(
    explanations: List[Dict[str, Any]], filepath: str
) -> None:
    """Save counterfactual explanations to JSON."""
    with open(filepath, "w") as f:
        json.dump(explanations, f, indent=2, default=str)


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    # Load model and data
    model = joblib.load("balanced_stress_model.pkl")
    data = pd.read_csv("StressLevelDataset.csv")
    
    feature_names = [
        "anxiety_level", "self_esteem", "mental_health_history", "depression",
        "headache", "blood_pressure", "sleep_quality", "breathing_problem",
        "noise_level", "living_conditions", "safety", "basic_needs",
        "academic_performance", "study_load", "teacher_student_relationship",
        "future_career_concerns", "social_support", "peer_pressure",
        "extracurricular_activities", "bullying",
    ]
    
    continuous_features = [
        "anxiety_level", "self_esteem", "depression", "headache", "blood_pressure",
        "sleep_quality", "breathing_problem", "noise_level", "living_conditions",
        "safety", "basic_needs", "academic_performance", "study_load",
        "teacher_student_relationship", "future_career_concerns", "social_support",
        "peer_pressure", "extracurricular_activities", "bullying",
    ]
    
    # Initialize explainer
    explainer = CounterfactualExplainer(
        model=model,
        dataset=data,
        feature_names=feature_names,
        continuous_features=continuous_features,
        risk_threshold=0.4,
    )
    
    # Get high-risk students
    predictions = model.predict(data[feature_names])
    high_risk_mask = predictions == 2
    high_risk_data = data[high_risk_mask].head(5)
    
    # Generate counterfactuals
    explanations = explainer.explain_batch(high_risk_data[feature_names])
    
    # Save results
    save_counterfactual_results(explanations, "counterfactual_explanations.json")
    print("Counterfactual explanations saved to counterfactual_explanations.json")
    print(json.dumps(explanations[:1], indent=2, default=str))
