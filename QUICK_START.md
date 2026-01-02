# Quick Start Guide: Causal Explainability System

This guide walks you through running the causal explainability system step-by-step.

---

## Step 1: Install Dependencies

```bash
pip install -r requirements_causal.txt
```

Key packages:
- `dice-ml` — Counterfactual explanations
- `pgmpy` — Causal discovery
- `streamlit` — Dashboard
- `google-generativeai` — LLM (Gemini)

---

## Step 2: Prepare Model & Data

Ensure these files exist in the project directory:

1. **`balanced_stress_model.pkl`** — Trained sklearn classifier
   - Should have `.predict()` and `.predict_proba()` methods
   - Expects 20 features as input

2. **`StressLevelDataset.csv`** — Training dataset
   - Columns: 20 feature columns + 1 target column (`stress_level`)
   - Used for causal structure learning and counterfactual generation

3. **`.env` file** — Environment variables
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

---

## Step 3: Run the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard now includes:
- **Assessment Tab**: Run prediction + get causal insights
- **Risk Drivers Tab**: See key factors (unchanged from before)
- **History Tab**: Track assessments over time (unchanged)
- **Resources Tab**: Links to support (unchanged)
- **Chatbot Tab** ⭐ **NEW**: AI assistant with personalized, causal guidance

---

## Step 4: Generate Explanations Programmatically

### Generate Counterfactuals for One Student

```python
import pandas as pd
import joblib
from counterfactual_engine import CounterfactualExplainer

# Load model and sample data
model = joblib.load("balanced_stress_model.pkl")
data = pd.read_csv("StressLevelDataset.csv")

# Feature names (must match training data)
feature_names = [
    "anxiety_level", "self_esteem", "mental_health_history", "depression",
    "headache", "blood_pressure", "sleep_quality", "breathing_problem",
    "noise_level", "living_conditions", "safety", "basic_needs",
    "academic_performance", "study_load", "teacher_student_relationship",
    "future_career_concerns", "social_support", "peer_pressure",
    "extracurricular_activities", "bullying",
]

# Initialize counterfactual explainer
explainer = CounterfactualExplainer(
    model=model,
    dataset=data[feature_names],
    feature_names=feature_names,
    continuous_features=feature_names,  # All features are continuous
    risk_threshold=0.4,
)

# Get a high-risk student
predictions = model.predict(data[feature_names])
high_risk_idx = [i for i, p in enumerate(predictions) if p == 2][0]
high_risk_student = data[feature_names].iloc[[high_risk_idx]]

# Generate counterfactuals
explanation = explainer.generate_counterfactuals(high_risk_student, num_counterfactuals=3)
print(f"Original Risk: {explanation['original_risk']:.2f}")
print(f"Number of Counterfactuals: {len(explanation['counterfactuals'])}")

# See what changed
for i, cf in enumerate(explanation['counterfactuals']):
    print(f"\nCounterfactual {i+1}:")
    print(f"  New Risk: {cf['new_risk']:.2f}")
    print(f"  Changes:")
    for feature, info in cf['changes'].items():
        print(f"    - {feature}: {info['original']:.1f} → {info['counterfactual']:.1f}")
```

### Learn Causal Structure

```python
from causal_discovery import discover_and_save_causal_structure

# Learn causal DAG from data
disco = discover_and_save_causal_structure(
    data=data[feature_names],
    feature_names=feature_names,
    output_file="causal_structure.json",
    domain_constraints={
        # Optional: prevent certain edges
        # "sleep_quality": ["anxiety_level", "depression"]
    }
)

# Query specific relationships
result = disco.query_causal_influence("sleep_quality", "anxiety_level")
print(f"Sleep → Anxiety: {result['causal_strength']}")

# Estimate intervention effects
effects = disco.estimate_intervention_effect("sleep_quality", data[feature_names])
print(f"Improving sleep would affect: {effects}")
```

### Generate Personalized Interventions

```python
from intervention_engine import InterventionEngine

# Initialize engine
engine = InterventionEngine(model, feature_names)

# Generate interventions for a student
interventions = engine.generate_interventions(
    high_risk_student,
    counterfactual_explanations=explanation,  # Optional: use counterfactual insights
)

# View natural language summary
print(interventions["natural_language"])

# View structured interventions
for i, intervention in enumerate(interventions["interventions"][:3], 1):
    print(f"\n{i}. {intervention.get('feature', 'Wellbeing').upper()}")
    for action in intervention.get("actions", [])[:2]:
        print(f"   - {action}")
```

### Unified Approach: ExplainabilityManager

```python
from explainability_manager import create_manager

# Create manager (lazy-loads models/data)
manager = create_manager(
    model_path="balanced_stress_model.pkl",
    dataset_path="StressLevelDataset.csv",
    cache_dir="explainability_cache",
)

# Generate full explanation for one student
explanation = manager.explain_instance(
    high_risk_student,
    student_id="S0001",
    include_counterfactuals=True,
    include_causal=True,
    include_interventions=True,
    save_results=True,  # Saves to explainability_cache/
)

# View results
print("=== COUNTERFACTUALS ===")
if explanation["counterfactuals"]:
    for cf in explanation["counterfactuals"]["counterfactuals"][:1]:
        print(f"Changes: {list(cf['changes'].keys())}")
        print(f"New Risk: {cf['new_risk']:.2f}")

print("\n=== CAUSAL INSIGHTS ===")
if explanation["causal_insights"]:
    for relationship, insight in explanation["causal_insights"].items():
        print(f"{relationship}: {insight['causal_strength']}")

print("\n=== INTERVENTIONS ===")
if explanation["interventions"]:
    print(explanation["interventions"].get("natural_language", ""))

# Get summary stats
print("\n=== SUMMARY ===")
stats = manager.get_summary_stats()
print(f"Total students: {stats['total_students']}")
print(f"High-risk: {stats['high_risk_count']}")
```

---

## Step 5: Batch Processing

Generate explanations for all high-risk students:

```python
# Get top 10 high-risk students
explanations = manager.get_high_risk_explanations(top_n=10)

print(f"Generated explanations for {len(explanations)} students")

# Save batch results
import json
with open("batch_explanations.json", "w") as f:
    json.dump(explanations, f, indent=2, default=str)

# Analyze results
for exp in explanations[:3]:
    print(f"\nStudent {exp['student_id']}:")
    print(f"  Risk: {exp['counterfactuals']['original_risk']:.2f}")
    if exp['counterfactuals']['counterfactuals']:
        cf = exp['counterfactuals']['counterfactuals'][0]
        print(f"  Can reduce to: {cf['new_risk']:.2f}")
        print(f"  Key changes: {list(cf['changes'].keys())[:3]}")
```

---

## Step 6: Use in Chatbot

The chatbot automatically uses explainability when available:

1. **Student runs assessment** → Prediction + confidence generated
2. **Student asks chatbot a question** → System loads recent assessment
3. **Explainability engine activates** → Generates counterfactual + causal insights
4. **Chatbot response** → Incorporates insights for personalized answer

Example:
```
Student: "How can I reduce my stress?"
System: [Loads assessment] → [Generates counterfactuals] → [Creates interventions]
Bot: "Based on your recent assessment, improving sleep by 1-2 hours and 
      connecting with friends weekly could significantly reduce anxiety. 
      Would you like sleep tips or support resources?"
```

---

## Step 7: Customize & Extend

### Modify Intervention Rules

Edit `intervention_engine.py` → `InterventionEngine.INTERVENTION_RULES`:

```python
INTERVENTION_RULES = {
    ("sleep_quality", "low"): {
        "category": InterventionCategory.SLEEP_HYGIENE,
        "priority": "high",
        "actions": [
            "Set consistent sleep schedule...",
            "Create wind-down routine...",
            "YOUR_NEW_ACTION_HERE...",
        ],
        "rationale": "Sleep is foundational...",
    },
    # Add more rules
}
```

### Add Domain Constraints to Causal Discovery

When causal structure learning, specify what relationships **cannot** exist:

```python
domain_constraints = {
    "sleep_quality": ["anxiety_level", "depression"],  # Sleep not caused by mood
    "academic_performance": ["bullying"],  # Performance not solely caused by bullying
}

disco = CausalDiscovery(
    data[feature_names],
    feature_names,
    domain_constraints=domain_constraints,
)
```

### Adjust Counterfactual Thresholds

Change how much risk reduction is needed for "success":

```python
explainer = CounterfactualExplainer(
    model=model,
    dataset=data[feature_names],
    feature_names=feature_names,
    risk_threshold=0.3,  # Stricter (require low risk)
)
```

---

## Troubleshooting

### Error: "DiCE library not found"

```bash
pip install dice-ml scikit-learn
```

### Error: "pgmpy not found"

```bash
pip install pgmpy networkx
```

### Error: "Model file not found"

Ensure `balanced_stress_model.pkl` exists in the current directory:

```bash
ls balanced_stress_model.pkl  # Should exist
```

### Error: "GEMINI_API_KEY not found"

Create a `.env` file in the project directory:

```
GEMINI_API_KEY=your_actual_key_here
```

### Causal Discovery is Slow

PC algorithm can be slow on large datasets. For faster results:
- Use fewer features
- Reduce dataset size (sample)
- Lower `significance_level` in `CausalDiscovery` (default 0.05)

```python
disco = CausalDiscovery(
    data[feature_names],
    feature_names,
    significance_level=0.10,  # More lenient = faster
)
```

---

## Next Steps

1. **Dashboard**: Run `streamlit run app.py` and interact with the chatbot
2. **Batch Analysis**: Generate explanations for all high-risk students
3. **Validation**: Have clinicians review intervention quality
4. **Deployment**: Integrate into production systems
5. **Research**: Publish explainability methodology and results

---

## Questions?

Refer to:
- `CAUSAL_EXPLAINABILITY_README.md` — Full documentation
- Code docstrings — Implementation details
- Individual module files — Function signatures and examples

---

**Good luck with your mental health risk prediction system! 🎓**
