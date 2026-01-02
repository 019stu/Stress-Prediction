"""
Personalized Intervention Engine
==================================

This module converts counterfactual changes and causal relationships into
actionable, rule-based interventions. It generates natural language
recommendations tailored to each student's specific risk profile.

Research orientation:
- Bridges explainability (counterfactuals + causality) and clinical utility.
- Rule-based personalization (deterministic, interpretable).
- Grounded in evidence-based mental health interventions.
- Outputs both structured and natural language recommendations.
"""

import pandas as pd
import json
from typing import List, Dict, Any, Tuple, Optional
from enum import Enum


class InterventionCategory(Enum):
    """Categories of mental health interventions."""
    SLEEP_HYGIENE = "sleep_hygiene"
    STRESS_MANAGEMENT = "stress_management"
    SOCIAL_CONNECTION = "social_connection"
    ACADEMIC_SUPPORT = "academic_support"
    PHYSICAL_WELLNESS = "physical_wellness"
    PROFESSIONAL_HELP = "professional_help"


class InterventionEngine:
    """
    Generates personalized, actionable interventions based on:
    1. Counterfactual explanations (what needs to change).
    2. Causal insights (why those changes matter).
    3. Domain rules (evidence-based mental health practices).
    """
    
    # Domain-based intervention rules
    INTERVENTION_RULES = {
        # Sleep-related interventions
        ("sleep_quality", "low"): {
            "category": InterventionCategory.SLEEP_HYGIENE,
            "priority": "high",
            "actions": [
                "Set a consistent sleep schedule: same bedtime and wake time daily.",
                "Create a wind-down routine 30 min before bed (no screens).",
                "Aim for 7-9 hours of sleep nightly; track progress.",
            ],
            "rationale": "Sleep is foundational for emotional regulation and stress recovery.",
        },
        # Anxiety management
        ("anxiety_level", "high"): {
            "category": InterventionCategory.STRESS_MANAGEMENT,
            "priority": "high",
            "actions": [
                "Practice 5-minute breathing exercises (box breathing: 4-4-4-4).",
                "Use grounding techniques when overwhelmed (5 senses check-in).",
                "Journal for 10 min daily to externalize worries.",
            ],
            "rationale": "Anxiety benefits from somatic and cognitive techniques.",
        },
        # Social support
        ("social_support", "low"): {
            "category": InterventionCategory.SOCIAL_CONNECTION,
            "priority": "high",
            "actions": [
                "Schedule one meaningful social interaction per week (call, coffee, activity).",
                "Join a club or study group aligned with interests.",
                "Reach out to one trusted person about how you're feeling.",
            ],
            "rationale": "Social connection is a primary buffer against stress and anxiety.",
        },
        # Academic performance
        ("academic_performance", "low"): {
            "category": InterventionCategory.ACADEMIC_SUPPORT,
            "priority": "moderate",
            "actions": [
                "Break large assignments into smaller tasks with mini-deadlines.",
                "Attend office hours to clarify difficult concepts early.",
                "Form a study group for accountability and peer support.",
            ],
            "rationale": "Proactive academic engagement reduces stress and builds confidence.",
        },
        # Depression
        ("depression", "high"): {
            "category": InterventionCategory.PROFESSIONAL_HELP,
            "priority": "high",
            "actions": [
                "Schedule an appointment with campus counseling (confidential, free).",
                "Engage in one enjoyable activity daily (even if small).",
                "Reach out to someone you trust about your mood.",
            ],
            "rationale": "Persistent low mood requires professional support.",
        },
        # Excessive study load
        ("study_load", "high"): {
            "category": InterventionCategory.ACADEMIC_SUPPORT,
            "priority": "moderate",
            "actions": [
                "Review course load; consider dropping or auditing if viable.",
                "Use time-blocking: 50 min focused work + 10 min break cycles.",
                "Delegate or seek help on non-essential tasks.",
            ],
            "rationale": "Unsustainable workload increases burnout; pacing is critical.",
        },
        # Low extracurricular engagement
        ("extracurricular_activities", "low"): {
            "category": InterventionCategory.PHYSICAL_WELLNESS,
            "priority": "moderate",
            "actions": [
                "Choose one enjoyable activity: sports, arts, clubs, volunteering.",
                "Schedule it as non-negotiable time (same slot each week).",
                "Track how it affects your mood and stress.",
            ],
            "rationale": "Recreation provides balance, joy, and stress relief.",
        },
        # Career concerns
        ("future_career_concerns", "high"): {
            "category": InterventionCategory.ACADEMIC_SUPPORT,
            "priority": "low",
            "actions": [
                "Meet with academic advisor to clarify major/career options.",
                "Informational interview with a professional in your field.",
                "Reframe: focus on learning and growth, not distant outcomes.",
            ],
            "rationale": "Clarity and small steps reduce anxiety about the future.",
        },
    }
    
    def __init__(
        self,
        model,
        feature_names: List[str],
        causal_discovery=None,
        risk_threshold: float = 0.5,
    ):
        """
        Initialize the Intervention Engine.
        
        Args:
            model: Trained classifier (for risk evaluation).
            feature_names: List of feature names.
            causal_discovery: Optional CausalDiscovery object for causal insights.
            risk_threshold: Probability above which a student is considered high-risk.
        """
        self.model = model
        self.feature_names = feature_names
        self.causal_discovery = causal_discovery
        self.risk_threshold = risk_threshold
    
    def generate_interventions(
        self,
        student_data: pd.DataFrame,
        counterfactual_explanations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate personalized interventions for a student.
        
        Args:
            student_data: Single-row DataFrame with student features.
            counterfactual_explanations: Optional counterfactual dict from counterfactual_engine.
        
        Returns:
            Dictionary with structured and natural language interventions.
        """
        # Evaluate current risk
        risk_proba = self.model.predict_proba(student_data)[0]
        high_risk_prob = float(risk_proba[2])  # Assuming 2 = high risk
        
        # Identify key risk drivers (thresholded features)
        risk_drivers = self._identify_risk_drivers(student_data.iloc[0])
        
        # Map risk drivers to interventions
        interventions = []
        for feature, severity in risk_drivers:
            rule_key = (feature, severity)
            if rule_key in self.INTERVENTION_RULES:
                rule = self.INTERVENTION_RULES[rule_key].copy()
                rule["feature"] = feature
                interventions.append(rule)
        
        # Prioritize interventions
        interventions = sorted(interventions, key=lambda x: self._priority_score(x))
        
        # Generate natural language summary
        nl_summary = self._generate_natural_language_summary(
            risk_drivers, interventions, counterfactual_explanations
        )
        
        return {
            "current_risk": high_risk_prob,
            "risk_drivers": risk_drivers,
            "interventions": interventions,
            "natural_language": nl_summary,
            "recommended_actions": self._extract_top_actions(interventions),
        }
    
    def _identify_risk_drivers(self, student_row: pd.Series) -> List[Tuple[str, str]]:
        """
        Identify which features are pushing the student toward high risk.
        
        Uses percentile-based thresholding:
        - Top 25% = high risk
        - 25-75% = moderate risk
        - Bottom 25% = low (for protective factors)
        
        Returns:
            List of (feature, severity) tuples.
        """
        risk_drivers = []
        
        # Features where HIGH values = high risk
        risk_increasing = [
            "anxiety_level", "depression", "headache", "blood_pressure",
            "breathing_problem", "noise_level", "peer_pressure", "bullying",
            "study_load", "future_career_concerns",
        ]
        
        # Features where LOW values = high risk (protective factors)
        protective_factors = [
            "self_esteem", "sleep_quality", "living_conditions", "safety",
            "basic_needs", "academic_performance", "social_support",
            "extracurricular_activities", "teacher_student_relationship",
        ]
        
        for feature in risk_increasing:
            if feature in student_row.index:
                value = student_row[feature]
                # Rough thresholding: values > 60th percentile = high
                if value > 10:  # Assuming 0-20 scale
                    risk_drivers.append((feature, "high"))
                elif value > 5:
                    risk_drivers.append((feature, "moderate"))
        
        for feature in protective_factors:
            if feature in student_row.index:
                value = student_row[feature]
                # Rough thresholding: values < 40th percentile = problematic
                if value < 2:  # Assuming 1-5 scale
                    risk_drivers.append((feature, "low"))
                elif value < 3:
                    risk_drivers.append((feature, "moderate"))
        
        return risk_drivers
    
    def _priority_score(self, intervention: Dict[str, Any]) -> int:
        """
        Score interventions for prioritization (lower = higher priority).
        
        Priority order:
        1. Professional help (if severity warrants)
        2. Sleep/stress management (foundational)
        3. Social/academic support
        4. Lifestyle/career planning
        """
        priority_map = {
            InterventionCategory.PROFESSIONAL_HELP: 1,
            InterventionCategory.SLEEP_HYGIENE: 2,
            InterventionCategory.STRESS_MANAGEMENT: 2,
            InterventionCategory.SOCIAL_CONNECTION: 3,
            InterventionCategory.ACADEMIC_SUPPORT: 4,
            InterventionCategory.PHYSICAL_WELLNESS: 5,
        }
        
        base_score = priority_map.get(intervention["category"], 10)
        
        # Adjust by stated priority
        if intervention.get("priority") == "high":
            base_score -= 0.5
        elif intervention.get("priority") == "low":
            base_score += 0.5
        
        return base_score
    
    def _generate_natural_language_summary(
        self,
        risk_drivers: List[Tuple[str, str]],
        interventions: List[Dict[str, Any]],
        counterfactuals: Optional[Dict[str, Any]],
    ) -> str:
        """
        Generate an empathetic, actionable natural language summary.
        
        Combines counterfactual insights with intervention recommendations.
        """
        lines = []
        
        # Opening: empathetic acknowledgment
        lines.append(
            "📊 **Your Personalized Support Plan**\n"
            "Based on your assessment, here's what's impacting your wellbeing "
            "and what could help:"
        )
        
        # Key drivers
        if risk_drivers:
            lines.append("\n🎯 **What we noticed:**")
            for feature, severity in risk_drivers[:3]:  # Top 3
                friendly_name = feature.replace("_", " ").title()
                if severity == "high":
                    lines.append(f"- {friendly_name} is higher than ideal right now.")
                else:
                    lines.append(f"- {friendly_name} could use some attention.")
        
        # Counterfactual insights
        if counterfactuals and counterfactuals.get("counterfactuals"):
            lines.append("\n🔄 **What could change things:**")
            cf = counterfactuals["counterfactuals"][0]
            for feat, info in cf.get("changes", {}).items():
                friendly_name = feat.replace("_", " ").title()
                direction = info["direction"]
                magnitude = info["change_magnitude"]
                lines.append(
                    f"- Increasing {friendly_name} by ~{magnitude:.1f} units "
                    f"could meaningfully reduce stress."
                )
        
        # Top interventions
        if interventions:
            lines.append("\n💡 **Where to start (in order):**")
            for i, intervention in enumerate(interventions[:3], 1):
                feat = intervention.get("feature", "Wellbeing")
                actions = intervention.get("actions", [])
                if actions:
                    lines.append(f"{i}. **{feat.replace('_', ' ').title()}**")
                    for action in actions[:2]:  # Top 2 actions
                        lines.append(f"   - {action}")
        
        # Closing
        lines.append(
            "\n✨ **Remember:** Small, consistent changes beat big overhauls. "
            "Pick 1–2 things this week and build from there. "
            "You've got this! 💪"
        )
        
        return "\n".join(lines)
    
    def _extract_top_actions(self, interventions: List[Dict[str, Any]]) -> List[str]:
        """Extract top 5 actionable steps from interventions."""
        actions = []
        for intervention in interventions[:2]:  # Top 2 interventions
            for action in intervention.get("actions", [])[:2]:
                actions.append(action)
                if len(actions) >= 5:
                    break
            if len(actions) >= 5:
                break
        return actions
    
    def to_json(self, interventions: Dict[str, Any]) -> str:
        """Serialize interventions to JSON."""
        # Convert enum to string for JSON serialization
        def enum_handler(obj):
            if isinstance(obj, InterventionCategory):
                return obj.value
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
        
        return json.dumps(interventions, indent=2, default=enum_handler)


def generate_and_save_interventions(
    model,
    student_data: pd.DataFrame,
    feature_names: List[str],
    counterfactual_explanations: Optional[Dict[str, Any]] = None,
    output_file: str = "personalized_interventions.json",
) -> Dict[str, Any]:
    """
    Convenience function to generate and save interventions.
    
    Args:
        model: Trained classifier.
        student_data: Single-row DataFrame with student.
        feature_names: Feature names.
        counterfactual_explanations: Optional counterfactual dict.
        output_file: Path to save JSON.
    
    Returns:
        Generated intervention dictionary.
    """
    engine = InterventionEngine(model, feature_names)
    interventions = engine.generate_interventions(student_data, counterfactual_explanations)
    
    with open(output_file, "w") as f:
        f.write(engine.to_json(interventions))
    
    print(f"Interventions saved to {output_file}")
    return interventions


# ============================================================================
# Example Usage
# ============================================================================
if __name__ == "__main__":
    import joblib
    
    # Load model
    model = joblib.load("balanced_stress_model.pkl")
    
    feature_names = [
        "anxiety_level", "self_esteem", "mental_health_history", "depression",
        "headache", "blood_pressure", "sleep_quality", "breathing_problem",
        "noise_level", "living_conditions", "safety", "basic_needs",
        "academic_performance", "study_load", "teacher_student_relationship",
        "future_career_concerns", "social_support", "peer_pressure",
        "extracurricular_activities", "bullying",
    ]
    
    # Sample high-risk student
    sample_data = pd.DataFrame([{
        "anxiety_level": 15,
        "self_esteem": 5,
        "mental_health_history": 1,
        "depression": 18,
        "headache": 4,
        "blood_pressure": 3,
        "sleep_quality": 1,
        "breathing_problem": 5,
        "noise_level": 3,
        "living_conditions": 1,
        "safety": 1,
        "basic_needs": 1,
        "academic_performance": 2,
        "study_load": 5,
        "teacher_student_relationship": 2,
        "future_career_concerns": 5,
        "social_support": 1,
        "peer_pressure": 5,
        "extracurricular_activities": 0,
        "bullying": 5,
    }])
    
    # Generate interventions
    engine = InterventionEngine(model, feature_names)
    interventions = engine.generate_interventions(sample_data)
    
    # Print results
    print(interventions["natural_language"])
    print("\n=== Structured Interventions ===")
    print(json.dumps(interventions, indent=2, default=str)[:500])
