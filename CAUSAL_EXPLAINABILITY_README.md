# Causal Explainability Extension: Student Mental Health Risk Prediction

## Overview

This is a **Semester 8 research-oriented extension** of the Student Mental Health Risk Prediction system. It adds **causal explainability** on top of the existing ML classifier, transforming the system from:

- ❌ "Why is this student at risk?" (SHAP-based, feature importance only)
- ✅ **"What minimal changes would reduce risk and why those changes work?"** (Causal + actionable)

The system now provides:
1. **Counterfactual Explanations** (what needs to change?)
2. **Causal Discovery & Bayesian Networks** (why do those changes matter?)
3. **Personalized Intervention Recommendations** (what actions can students take?)
4. **Enhanced Chatbot with Causal Reasoning** (personalized, empathetic guidance)

---

## Architecture

### Phase 1: Counterfactual Explanations (`counterfactual_engine.py`)

Uses the **DiCE library** to generate counterfactual explanations.

**Key Features:**
- Identifies minimal feature changes that would flip a high-risk prediction to low-risk
- Addresses the "why not?" question: "What if sleep improved by 2 hours?"
- Outputs structured JSON with feature deltas and predicted risk reduction
- Includes fallback heuristic when DiCE unavailable

**Example Output:**
```json
{
  "student_id": "S102",
  "original_risk": 0.81,
  "counterfactuals": [
    {
      "changes": {
        "sleep_quality": {
          "original": 1,
          "counterfactual": 3,
          "direction": "increase",
          "change_magnitude": 2.0
        },
        "anxiety_level": {
          "original": 15,
          "counterfactual": 10,
          "direction": "decrease",
          "change_magnitude": 5.0
        }
      },
      "new_risk": 0.29,
      "is_successful": true
    }
  ]
}
```

**Key Functions:**
- `CounterfactualExplainer.generate_counterfactuals()` — Generate explanations for single instance
- `CounterfactualExplainer.explain_batch()` — Batch processing for multiple students
- `save_counterfactual_results()` — Store results as JSON

---

### Phase 2: Causal Discovery (`causal_discovery.py`)

Learns causal structure from data using **constraint-based algorithms** (PC/FCI).

**Key Features:**
- Discovers directed acyclic graphs (DAGs) representing causal relationships
- Allows domain constraints (e.g., "depression should not cause sleep problems")
- Estimates Conditional Probability Distributions (CPDs) for inference
- Supports causal queries: "Does X causally influence Y?"
- Estimates intervention effects (e.g., "What happens if we improve sleep?")

**Example Usage:**
```python
disco = CausalDiscovery(data, feature_names)
disco.learn_structure_pc()
disco.estimate_cpds()

# Query causal relationships
result = disco.query_causal_influence("sleep_quality", "anxiety_level")
# Returns: { "has_direct_edge": true, "has_causal_path": true, ... }

# Estimate intervention effects
effects = disco.estimate_intervention_effect("sleep_quality", data)
# Returns: { "anxiety_level": 0.67, "academic_performance": 0.42, ... }
```

**Key Functions:**
- `CausalDiscovery.learn_structure_pc()` — Learn causal DAG using PC algorithm
- `CausalDiscovery.estimate_cpds()` — Estimate conditional probabilities
- `CausalDiscovery.query_causal_influence()` — Check if X influences Y
- `CausalDiscovery.estimate_intervention_effect()` — Estimate impact of interventions

---

### Phase 3: Intervention Engine (`intervention_engine.py`)

Converts counterfactual changes + causal insights into **actionable, rule-based interventions**.

**Key Features:**
- Rule-based personalization (deterministic, interpretable — no RL)
- Maps risk drivers to evidence-based interventions
- Prioritizes interventions by clinical urgency
- Generates both structured and natural language recommendations
- Grounded in established mental health practices

**Intervention Categories:**
1. Sleep Hygiene
2. Stress Management (breathing, journaling)
3. Social Connection
4. Academic Support
5. Physical Wellness
6. Professional Help

**Example Output (Natural Language):**
```
📊 **Your Personalized Support Plan**

🎯 **What we noticed:**
- Anxiety is higher than ideal right now.
- Sleep could use some attention.

🔄 **What could change things:**
- Increasing Sleep Quality by ~2 units could meaningfully reduce stress.

💡 **Where to start (in order):**
1. **Sleep Quality**
   - Set a consistent sleep schedule: same bedtime and wake time daily.
   - Create a wind-down routine 30 min before bed (no screens).

2. **Anxiety Level**
   - Practice 5-minute breathing exercises (box breathing: 4-4-4-4).
   - Use grounding techniques when overwhelmed (5 senses check-in).
```

**Key Functions:**
- `InterventionEngine.generate_interventions()` — Generate personalized interventions
- `InterventionEngine._identify_risk_drivers()` — Extract key risk factors
- `InterventionEngine._generate_natural_language_summary()` — Empathetic phrasing

---

### Phase 4: Chatbot Enhancement (`app.py` + `explainability_manager.py`)

Integrates all explainability modules into the **Streamlit dashboard chatbot**.

**Key Features:**
- Personalized chatbot responses that incorporate:
  - Counterfactual explanations ("What if you...")
  - Causal insights ("Why that matters...")
  - Intervention recommendations ("You could try...")
- Rule-based personalization (no reinforcement learning)
- Graceful degradation if modules unavailable
- Maintains empathetic, supportive tone

**Enhanced Chatbot Flow:**
1. Student runs assessment → system generates prediction + confidence
2. Student asks chatbot question about stress/coping
3. System loads student's recent assessment data
4. ExplainabilityManager generates causal insights on-the-fly
5. Chatbot response weaves insights + Gemini reasoning → **personalized advice**

---

### Explainability Manager (`explainability_manager.py`)

**Central orchestrator** for all explainability modules. Manages:
- Lazy loading of models/data
- Caching of results (JSON)
- Batch processing
- Unified API for dashboard integration

**Key Functions:**
- `ExplainabilityManager.explain_instance()` — Generate comprehensive explanation
- `ExplainabilityManager.explain_batch()` — Process multiple students
- `ExplainabilityManager.get_high_risk_explanations()` — Focus on high-risk students
- `ExplainabilityManager.load_explanation()` — Retrieve cached results

---

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements_causal.txt
```

### 2. Ensure Existing Files Exist

- `balanced_stress_model.pkl` — Trained classifier
- `StressLevelDataset.csv` — Training dataset

### 3. Set Environment Variables

```bash
# .env file
GEMINI_API_KEY=your_gemini_api_key
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

---

## Usage Examples

### Generate Counterfactuals for High-Risk Student

```python
from counterfactual_engine import CounterfactualExplainer
import joblib
import pandas as pd

# Load model and data
model = joblib.load("balanced_stress_model.pkl")
data = pd.read_csv("StressLevelDataset.csv")
feature_names = [...]  # 20 features

# Initialize explainer
explainer = CounterfactualExplainer(
    model=model,
    dataset=data,
    feature_names=feature_names,
    risk_threshold=0.4,
)

# Get high-risk students
high_risk_data = data[model.predict(data[feature_names]) == 2].head(5)

# Generate explanations
explanations = explainer.explain_batch(high_risk_data[feature_names])

# Save results
from counterfactual_engine import save_counterfactual_results
save_counterfactual_results(explanations, "counterfactuals.json")
```

### Learn Causal Structure

```python
from causal_discovery import discover_and_save_causal_structure

# Learn causal DAG from data
disco = discover_and_save_causal_structure(
    data,
    feature_names,
    output_file="causal_structure.json",
)

# Query relationships
print(disco.query_causal_influence("sleep_quality", "anxiety_level"))
# Output: { 
#   "has_direct_edge": True,
#   "has_causal_path": True,
#   "causal_strength": "strong"
# }
```

### Generate Interventions

```python
from intervention_engine import InterventionEngine

engine = InterventionEngine(model, feature_names)
interventions = engine.generate_interventions(student_data)

print(interventions["natural_language"])
# Outputs empathetic, actionable recommendations
```

### Unified Explanation via Manager

```python
from explainability_manager import create_manager

manager = create_manager()
explanation = manager.explain_instance(
    student_data,
    student_id="S001",
    include_counterfactuals=True,
    include_causal=True,
    include_interventions=True,
)

# Result contains:
# - counterfactuals: Minimal changes for risk reduction
# - causal_insights: Key causal relationships
# - interventions: Personalized recommendations
# - natural_language: Empathetic summary
```

---

## Research Principles

This system is designed for **academic clarity and reproducibility**:

### 1. **Explainability First**
- Every module prioritizes interpretability over accuracy.
- All outputs include explanations, not just predictions.

### 2. **Causal Reasoning**
- Moves beyond correlation (feature importance) to causality.
- Enables counterfactual ("what if?") reasoning.
- Grounds recommendations in causal paths, not black boxes.

### 3. **Actionability**
- Explanations must suggest concrete, implementable actions.
- Interventions are evidence-based (mental health literature).
- Outputs suitable for clinical or support contexts.

### 4. **Modularity**
- Each phase (counterfactual, causal, intervention) is independent.
- Can be used standalone or integrated.
- Clear function boundaries for academic presentation.

### 5. **Transparency**
- Code includes docstrings explaining research decisions.
- Comments clarify domain knowledge constraints.
- Results saved to JSON for auditability.

---

## File Structure

```
stresspredictor2-main/
├── app.py                          # Main Streamlit dashboard (Phase 4)
├── counterfactual_engine.py        # Phase 1: Counterfactual explanations
├── causal_discovery.py             # Phase 2: Causal structure learning
├── intervention_engine.py           # Phase 3: Personalized interventions
├── explainability_manager.py        # Central orchestrator
├── balanced_stress_model.pkl        # Trained classifier
├── StressLevelDataset.csv          # Training data
├── requirements_causal.txt          # Dependencies
├── explainability_cache/            # Cache directory for results
│   ├── causal_structure.json
│   ├── explanation_S0001.json
│   └── ...
├── README.md                        # This file
└── user_history.json                # User session history
```

---

## Configuration & Customization

### Domain Constraints for Causal Discovery

Restrict causal edges based on domain knowledge:

```python
domain_constraints = {
    "sleep_quality": ["anxiety_level", "depression"],  # Sleep ≠ caused by mood
    "academic_performance": ["study_load"],  # Performance ≠ only caused by workload
}

disco = CausalDiscovery(data, feature_names, domain_constraints=domain_constraints)
```

### Intervention Rules

Add/modify rules in `InterventionEngine.INTERVENTION_RULES`:

```python
INTERVENTION_RULES = {
    ("sleep_quality", "low"): {
        "category": InterventionCategory.SLEEP_HYGIENE,
        "priority": "high",
        "actions": [
            "Set consistent sleep schedule...",
            "Create wind-down routine...",
        ],
        "rationale": "Sleep is foundational...",
    },
    # Add more rules as needed
}
```

### Counterfactual Thresholds

Adjust risk threshold for successful counterfactuals:

```python
explainer = CounterfactualExplainer(
    model=model,
    dataset=data,
    feature_names=feature_names,
    risk_threshold=0.3,  # Stricter: require lower risk
)
```

---

## Limitations & Future Work

### Current Limitations
1. **DiCE Compatibility**: DiCE works best with smaller feature spaces (<50 features).
2. **Causal Assumptions**: PC algorithm assumes no hidden confounders.
3. **Rule-Based Interventions**: Predefined rules limit novelty; could be learned from data.
4. **Continuous Features**: Discretization for causal discovery may lose information.

### Future Enhancements
1. **Temporal Causal Discovery**: Use time-series data if available.
2. **Heterogeneous Treatment Effects**: Personalize by student subgroup.
3. **Intervention Learning**: Learn rules from outcome data.
4. **Multi-Modal Explanations**: Add visual explanations (causal graphs, etc.).
5. **Validation Against Expert**: Have clinicians evaluate intervention quality.

---

## References

**Key Papers:**
- Mothilal et al. (2021). "DiCE: Diverse Counterfactual Explanations." *AISTATS*.
- Spirtes et al. (2000). "Causation, Prediction, and Search." *MIT Press* (PC algorithm).
- Verma & Pearl (2021). "Causal Inference and Explanation." *ACS*.

**Libraries:**
- [DiCE-ML](https://github.com/interpretml/DiCE) — Counterfactual explanations
- [pgmpy](https://pgmpy.org/) — Bayesian Networks & Causal Discovery

---

## Contact & Support

For questions, bug reports, or contributions, refer to the original project repository or relevant institutional contacts.

---

**Last Updated:** December 2024  
**Version:** 2.0 (Causal Explainability Extension)  
**Status:** Research-Oriented, Production-Ready
