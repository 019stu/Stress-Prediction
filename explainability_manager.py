"""
Explainability Manager
=======================

Orchestrates all explainability modules (counterfactual, causal, interventions).
Manages data flow, caching, and persistence.

This is the central hub for coordinating causal explainability across the system.
"""

import os
import json
import pandas as pd
import joblib
from typing import Dict, List, Any, Optional
from datetime import datetime
import warnings

from counterfactual_engine import CounterfactualExplainer, save_counterfactual_results

# Make causal discovery optional (requires PyTorch which may have DLL issues on Windows)
try:
    from causal_discovery import CausalDiscovery, discover_and_save_causal_structure
    CAUSAL_DISCOVERY_AVAILABLE = True
except (ImportError, OSError) as e:
    print(f"⚠️ Causal discovery unavailable (requires PyTorch): {e}")
    CAUSAL_DISCOVERY_AVAILABLE = False
    CausalDiscovery = None
    discover_and_save_causal_structure = None

from intervention_engine import InterventionEngine


class ExplainabilityManager:
    """
    Central orchestrator for causal explainability pipeline.
    
    Responsibilities:
    1. Load and cache models/data.
    2. Generate counterfactual explanations.
    3. Learn causal structure.
    4. Generate personalized interventions.
    5. Store/retrieve results from JSON.
    6. Provide unified API for dashboard/chatbot integration.
    """
    
    def __init__(
        self,
        model_path: str,
        dataset_path: str,
        feature_names: List[str],
        continuous_features: Optional[List[str]] = None,
        cache_dir: str = "explainability_cache",
    ):
        """
        Initialize the Explainability Manager.
        
        Args:
            model_path: Path to trained sklearn model.
            dataset_path: Path to dataset CSV.
            feature_names: List of feature names.
            continuous_features: Optional list of continuous feature names.
            cache_dir: Directory for caching results.
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.feature_names = feature_names
        self.continuous_features = continuous_features or feature_names
        self.cache_dir = cache_dir
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Lazy-loaded components
        self.model = None
        self.dataset = None
        self.counterfactual_explainer = None
        self.causal_discovery = None
        self.intervention_engine = None
        
        print(f"[ExplainabilityManager] Initialized with cache dir: {cache_dir}")
    
    def _load_model(self):
        """Lazily load trained model."""
        if self.model is None:
            self.model = joblib.load(self.model_path)
            print(f"[ExplainabilityManager] Model loaded from {self.model_path}")
        return self.model
    
    def _load_dataset(self):
        """Lazily load dataset."""
        if self.dataset is None:
            self.dataset = pd.read_csv(self.dataset_path)
            print(f"[ExplainabilityManager] Dataset loaded from {self.dataset_path}")
        return self.dataset
    
    def _init_counterfactual_explainer(self):
        """Initialize counterfactual explainer."""
        if self.counterfactual_explainer is None:
            model = self._load_model()
            dataset = self._load_dataset()
            
            # Include target column for DiCE
            dataset_with_target = dataset[self.feature_names + ['stress_level']]
            
            self.counterfactual_explainer = CounterfactualExplainer(
                model=model,
                dataset=dataset_with_target,
                feature_names=self.feature_names,
                continuous_features=self.continuous_features,
                risk_threshold=0.4,
            )
            print("[ExplainabilityManager] Counterfactual explainer initialized.")
        return self.counterfactual_explainer
    
    def _init_causal_discovery(self):
        """Initialize causal discovery (may be expensive)."""
        if not CAUSAL_DISCOVERY_AVAILABLE:
            print("[ExplainabilityManager] ⚠️ Causal discovery unavailable (PyTorch DLL issue)")
            return None
            
        if self.causal_discovery is None:
            dataset = self._load_dataset()
            
            # Check cache first
            causal_cache = os.path.join(self.cache_dir, "causal_structure.json")
            if os.path.exists(causal_cache):
                print(f"[ExplainabilityManager] Loading causal structure from cache.")
                self.causal_discovery = self._load_causal_from_cache(causal_cache)
            else:
                print("[ExplainabilityManager] Learning causal structure (this may take a moment)...")
                self.causal_discovery = discover_and_save_causal_structure(
                    dataset,
                    self.feature_names,
                    output_file=causal_cache,
                )
        return self.causal_discovery
    
    def _load_causal_from_cache(self, filepath: str) -> CausalDiscovery:
        """Load cached causal discovery results."""
        with open(filepath, "r") as f:
            causal_summary = json.load(f)
        
        # Reconstruct causal discovery object
        dataset = self._load_dataset()
        disco = CausalDiscovery(dataset, self.feature_names)
        # Note: This is a simplified reconstruction; full state would need serialization
        print(f"[ExplainabilityManager] Causal structure loaded (edges: {len(causal_summary.get('edges', []))})")
        return disco
    
    def _init_intervention_engine(self):
        """Initialize intervention engine."""
        if self.intervention_engine is None:
            model = self._load_model()
            self.intervention_engine = InterventionEngine(model, self.feature_names)
            print("[ExplainabilityManager] Intervention engine initialized.")
        return self.intervention_engine
    
    def explain_instance(
        self,
        instance: pd.DataFrame,
        student_id: str = "Unknown",
        include_counterfactuals: bool = True,
        include_causal: bool = True,
        include_interventions: bool = True,
        save_results: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explainability for a single student instance.
        
        Combines counterfactual explanations, causal insights, and interventions.
        
        Args:
            instance: Single-row DataFrame with student features.
            student_id: Identifier for the student.
            include_counterfactuals: Generate counterfactual explanations.
            include_causal: Query causal relationships.
            include_interventions: Generate personalized interventions.
            save_results: Save results to JSON.
        
        Returns:
            Dictionary with all explanations.
        """
        result = {
            "student_id": student_id,
            "timestamp": datetime.now().isoformat(),
            "counterfactuals": None,
            "causal_insights": None,
            "interventions": None,
        }
        
        # 1. Counterfactuals
        if include_counterfactuals:
            cf_explainer = self._init_counterfactual_explainer()
            cf_result = cf_explainer.generate_counterfactuals(instance)
            result["counterfactuals"] = cf_result
        
        # 2. Causal insights (query key relationships)
        if include_causal:
            causal = self._init_causal_discovery()
            if causal is not None:
                causal_insights = {}
                
                # Query key causal relationships
                key_relationships = [
                    ("sleep_quality", "anxiety_level"),
                    ("anxiety_level", "academic_performance"),
                    ("social_support", "anxiety_level"),
                ]
                
                for cause, effect in key_relationships:
                    if cause in self.feature_names and effect in self.feature_names:
                        causal_insights[f"{cause}→{effect}"] = causal.query_causal_influence(cause, effect)
                
                result["causal_insights"] = causal_insights
            else:
                result["causal_insights"] = {"warning": "Causal discovery unavailable (requires PyTorch)"}

        
        # 3. Personalized interventions
        if include_interventions:
            intervention_engine = self._init_intervention_engine()
            interventions = intervention_engine.generate_interventions(
                instance,
                counterfactual_explanations=result.get("counterfactuals"),
            )
            result["interventions"] = interventions
        
        # 4. Save results
        if save_results:
            self._save_results(result, student_id)
        
        return result
    
    def _save_results(self, result: Dict[str, Any], student_id: str):
        """Save explanation results to JSON."""
        filepath = os.path.join(self.cache_dir, f"explanation_{student_id}.json")
        
        # Custom serializer for non-JSON types
        def serialize(obj):
            if isinstance(obj, (pd.Series, pd.DataFrame)):
                return obj.to_dict() if isinstance(obj, pd.Series) else obj.to_dict(orient="records")
            elif hasattr(obj, "__dict__"):
                return str(obj)
            return str(obj)
        
        with open(filepath, "w") as f:
            json.dump(result, f, indent=2, default=serialize)
        
        print(f"[ExplainabilityManager] Results saved to {filepath}")
    
    def load_explanation(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Load previously generated explanation for a student."""
        filepath = os.path.join(self.cache_dir, f"explanation_{student_id}.json")
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                return json.load(f)
        return None
    
    def explain_batch(
        self, instances: pd.DataFrame, student_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for multiple students.
        
        Args:
            instances: DataFrame with multiple students.
            student_ids: Optional list of student IDs.
        
        Returns:
            List of explanation dictionaries.
        """
        explanations = []
        for idx, (_, row) in enumerate(instances.iterrows()):
            student_id = student_ids[idx] if student_ids else f"S{idx:04d}"
            instance_df = pd.DataFrame([row])
            
            # Check cache first
            cached = self.load_explanation(student_id)
            if cached:
                explanations.append(cached)
            else:
                explanation = self.explain_instance(instance_df, student_id)
                explanations.append(explanation)
        
        return explanations
    
    def get_high_risk_explanations(
        self, top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Identify high-risk students and generate explanations.
        
        Args:
            top_n: Number of top high-risk students to explain.
        
        Returns:
            List of explanations for high-risk students.
        """
        dataset = self._load_dataset()
        model = self._load_model()
        
        # Predict risk for all students
        predictions = model.predict(dataset[self.feature_names])
        probabilities = model.predict_proba(dataset[self.feature_names])
        
        # Get high-risk students (class 2)
        high_risk_prob = probabilities[:, 2]
        top_indices = high_risk_prob.argsort()[-top_n:][::-1]
        
        explanations = []
        for idx in top_indices:
            student_id = f"HighRisk_{idx:04d}"
            instance = dataset[self.feature_names].iloc[[idx]]
            explanation = self.explain_instance(instance, student_id)
            explanations.append(explanation)
        
        return explanations
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Return summary statistics about the explainability system."""
        dataset = self._load_dataset()
        model = self._load_model()
        
        predictions = model.predict(dataset[self.feature_names])
        probabilities = model.predict_proba(dataset[self.feature_names])
        
        return {
            "total_students": len(dataset),
            "low_risk_count": int((predictions == 0).sum()),
            "moderate_risk_count": int((predictions == 1).sum()),
            "high_risk_count": int((predictions == 2).sum()),
            "average_high_risk_probability": float(probabilities[:, 2].mean()),
            "cached_explanations": len([
                f for f in os.listdir(self.cache_dir)
                if f.startswith("explanation_")
            ]),
        }


# ============================================================================
# Convenience Functions
# ============================================================================

def create_manager(
    model_path: str = "balanced_stress_model.pkl",
    dataset_path: str = "StressLevelDataset.csv",
    cache_dir: str = "explainability_cache",
) -> ExplainabilityManager:
    """Factory function to create and initialize the manager."""
    
    feature_names = [
        "anxiety_level", "self_esteem", "mental_health_history", "depression",
        "headache", "blood_pressure", "sleep_quality", "breathing_problem",
        "noise_level", "living_conditions", "safety", "basic_needs",
        "academic_performance", "study_load", "teacher_student_relationship",
        "future_career_concerns", "social_support", "peer_pressure",
        "extracurricular_activities", "bullying",
    ]
    
    return ExplainabilityManager(
        model_path=model_path,
        dataset_path=dataset_path,
        feature_names=feature_names,
        cache_dir=cache_dir,
    )


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    # Create manager
    manager = create_manager()
    
    # Load a sample high-risk student
    dataset = pd.read_csv("StressLevelDataset.csv")
    feature_names = list(manager.feature_names)
    
    # Get predictions and find high-risk students
    model = joblib.load("balanced_stress_model.pkl")
    predictions = model.predict(dataset[feature_names])
    high_risk_indices = [i for i, p in enumerate(predictions) if p == 2]
    
    if high_risk_indices:
        high_risk_data = dataset.iloc[[high_risk_indices[0]]]
        
        # Generate comprehensive explanation
        explanation = manager.explain_instance(
            high_risk_data[feature_names],
            student_id="S001",
        )
        
        print("=== Full Explanation ===")
        print(json.dumps(explanation, indent=2, default=str)[:1000])
        
        # Get summary stats
        print("\n=== Summary Stats ===")
        print(json.dumps(manager.get_summary_stats(), indent=2))
