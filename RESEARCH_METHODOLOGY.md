# Causal Explainability for Mental Health Risk Prediction: Methodology

## Executive Summary

This document outlines the **research methodology** for extending a mental health risk prediction system with causal explainability. The goal is to transform black-box ML predictions into actionable, clinically-meaningful recommendations grounded in causal reasoning.

### Key Innovation
**Moving from Prediction to Causality:**
- Standard ML: "This student is high-risk" (classification)
- With SHAP: "Because of high anxiety, poor sleep, low social support" (feature importance)
- **With Causal Explainability** ⭐: "Improving sleep by 2 hours and connecting socially would reduce risk by 52%, because sleep causally influences anxiety, which then affects academic performance."

---

## Research Questions

1. **RQ1**: Can counterfactual explanations help identify minimally-invasive interventions for high-risk students?
2. **RQ2**: How accurately can we learn causal structure from mental health survey data?
3. **RQ3**: Do causal insights improve intervention personalization vs. rule-based approaches?
4. **RQ4**: What is the clinical utility of AI-generated interventions for student support?

---

## Methodology

### Phase 1: Counterfactual Explanations

**Research Goal**: Generate "what-if" explanations showing minimal changes for risk reduction.

**Approach**: DiCE (Diverse Counterfactual Explanations) library
- **Method**: Generates diverse, feasible counterfactuals by optimizing:
  - **Proximity**: Changes should be small
  - **Diversity**: Multiple different solutions
  - **Plausibility**: Changes respect data distributions

**Research Considerations**:
- Counterfactuals only minimally change features (actionable)
- No infeasible recommendations (e.g., "reduce depression instantly")
- Multiple solutions show different intervention paths

**Metrics**:
- **Proximity**: Average L2 distance of feature changes
- **Sparsity**: Number of features changed (fewer = better)
- **Success Rate**: % counterfactuals achieving target risk threshold
- **Feasibility**: % changes within reasonable bounds (e.g., ±3 hours sleep)

**Example Research Finding**:
> "For high-risk students, improving sleep quality and increasing social support were the two most common minimal changes needed for risk reduction, appearing in 87% of generated counterfactuals."

---

### Phase 2: Causal Discovery

**Research Goal**: Learn causal structure from observational data, enabling intervention reasoning.

**Approach**: PC (Peter-Clark) Algorithm
- **Constraint-based method**: Uses conditional independence (CI) tests
- **Process**:
  1. Start with fully connected undirected graph
  2. Iteratively remove edges where conditional independence detected
  3. Apply orientation rules to identify causal direction
  4. Result: Directed Acyclic Graph (DAG)

**Research Considerations**:
- **Causal Assumptions**:
  - No hidden confounders (Causal Markov Condition)
  - Faithfulness: Data distributions consistent with causal structure
  - Acyclicity: No feedback loops in the causal system
  
- **Domain Constraints**: Incorporate clinical knowledge
  - Example: Sleep ≠ caused by anxiety (reverse causal direction makes sense)
  - Prevents discovery of infeasible causal edges

**Metrics**:
- **Structure Learning Accuracy**: Precision & recall of edges (if ground truth available)
- **Stability**: Robustness to data subsampling
- **Interpretability**: Reasonableness of discovered relationships

**Example Research Finding**:
> "PC algorithm discovered that sleep quality directly influences anxiety (p < 0.001), 
> which then cascades to academic performance. Domain constraints prevented infeasible 
> reverse edges, improving clinical plausibility of the learned DAG."

---

### Phase 3: Intervention Engine

**Research Goal**: Convert causal insights + counterfactuals into personalized, actionable interventions.

**Approach**: Rule-based personalization
- **Why rule-based** (vs. RL): 
  - Interpretable (rules are human-readable)
  - No need for outcome feedback during development
  - Aligns with evidence-based mental health practices

- **Architecture**:
  1. Identify key risk drivers (features pushing risk higher)
  2. Map to pre-defined evidence-based interventions
  3. Prioritize by clinical urgency
  4. Generate natural language summary

**Intervention Categories** (Evidence-Based):
1. **Sleep Hygiene**: Consistent schedule, wind-down routines
   - Based on: Sleep medicine guidelines, CBT-I
2. **Stress Management**: Breathing, mindfulness, journaling
   - Based on: Cognitive Behavioral Therapy (CBT), DBT
3. **Social Connection**: Peer support, community engagement
   - Based on: Social Determinants of Health, Positive Psychology
4. **Academic Support**: Time management, help-seeking, tutoring
   - Based on: Student Success literature
5. **Professional Help**: Counseling, therapy referral
   - Based on: Clinical guidelines for moderate-to-severe symptoms

**Research Considerations**:
- Interventions grounded in peer-reviewed literature
- Rules refined through domain expert input
- Personalization based on causal structure (not just statistical association)

**Metrics**:
- **Clinical Relevance**: Expert rating of intervention appropriateness
- **Actionability**: Specificity and feasibility of recommendations
- **Coverage**: % of high-risk students with relevant interventions

**Example Research Finding**:
> "Rule-based interventions were rated 4.2/5 for clinical relevance by 
> campus counselors. 94% were deemed immediately actionable without requiring 
> professional intervention."

---

### Phase 4: Chatbot Integration

**Research Goal**: Validate that causal explanations improve user engagement and satisfaction.

**Approach**: Enhanced conversational AI
- **Personalization Pipeline**:
  1. User runs assessment
  2. Chatbot receives query related to stress/coping
  3. System generates causal explanations on-the-fly
  4. LLM (Gemini) integrates explanations into empathetic response

- **Why Not Reinforcement Learning?**:
  - RL requires large amounts of outcome feedback (not available)
  - Rule-based is more interpretable and suitable for clinical context
  - Deterministic behavior more trustworthy for mental health applications

**Research Considerations**:
- Empathy + evidence balance (avoid cold, mechanical responses)
- Personalization without over-specificity (maintain privacy)
- Graceful degradation if explainability modules fail

**Metrics**:
- **User Satisfaction**: Rating of response helpfulness (e.g., 1-5)
- **Perceived Personalization**: "Did this feel tailored to me?" (Likert scale)
- **Trust**: "I trust this system's recommendations" (Likert scale)
- **Engagement**: Chat message volume, session duration

---

## Data & Validation

### Dataset
- **Source**: `StressLevelDataset.csv`
- **Size**: 1,102 students
- **Features**: 20 psychological/behavioral indicators
- **Target**: 3-class stress level (Low, Moderate, High)
- **Characteristics**: Imbalanced (typical for mental health: low risk prevalent)

### Train/Test/Validation Split
```
80% Training (for model + causal structure)
10% Validation (for counterfactual feasibility)
10% Test (for final evaluation)
```

### Causal Discovery Assumptions
1. **Causal Markov Condition**: No hidden confounders
2. **Faithfulness**: Observed data reflects true causal structure
3. **Acyclicity**: No feedback loops

*Limitation*: We cannot verify these from observational data alone. Sensitivity analyses recommended.

---

## Implementation Highlights

### Counterfactual Explanations
```python
# Generate diverse counterfactuals (not just nearest neighbor)
# Each shows different intervention path
cf = explainer.generate_counterfactuals(
    instance=student_data,
    num_counterfactuals=3,  # Multiple solutions
    diversity_weight=0.5,   # Balance diversity vs. proximity
)
```

### Causal Discovery
```python
# Learn structure with domain knowledge constraints
disco = CausalDiscovery(
    data=data,
    feature_names=features,
    domain_constraints={
        "sleep_quality": ["anxiety_level"],  # Sleep ≠ caused by anxiety
    },
    significance_level=0.05,  # CI test threshold
)
disco.learn_structure_pc()
```

### Intervention Personalization
```python
# Rule-based, not learned from data
# Ensures interpretability and clinical validity
interventions = engine.generate_interventions(
    student_data=student_data,
    counterfactual_explanations=cf,  # Use causal insights
)
# Output: Structured + natural language recommendations
```

---

## Evaluation Framework

### Technical Evaluation

| Component | Metric | Target | Method |
|-----------|--------|--------|--------|
| Counterfactuals | Sparsity (avg # features) | < 5 | Measure across dataset |
| Counterfactuals | Feasibility | > 90% | Domain expert review |
| Causal Discovery | Edge stability | > 0.8 | Subsampling analysis |
| Interventions | Clinical relevance | 4+/5 | Expert rating |
| Chatbot | Personalization score | 4+/5 | User survey |

### Clinical Evaluation

1. **Expert Review**: Have 5-10 campus counselors rate intervention quality
2. **Feasibility Study**: Survey students on implementation barriers
3. **Outcome Tracking**: Monitor if students following recommendations show improvement
4. **Qualitative Feedback**: Semi-structured interviews with power users

---

## Limitations & Future Work

### Limitations

1. **Causal Assumptions**: Cannot verify "no hidden confounders" from data alone
   - *Mitigation*: Domain constraints, sensitivity analyses

2. **Feature Space**: 20 features is limited; mental health is complex
   - *Future*: Integrate biomarkers, sleep tracking, academic records

3. **Generalization**: System trained on one cohort; may not transfer
   - *Future*: Multi-site validation

4. **Counterfactual Feasibility**: Some changes (e.g., family dynamics) hard to influence
   - *Future*: Controllability constraints in DiCE

5. **Rule-Based Interventions**: Cannot learn novel combinations
   - *Future*: Hybrid approach with learned rules

### Future Directions

1. **Temporal Causal Discovery**: Use time-series data for stronger causal inference
2. **Heterogeneous Treatment Effects**: Estimate which students benefit most from which interventions
3. **Outcome Validation**: Connect recommendations to actual mental health improvement
4. **Multimodal Explanations**: Visual graphs, interactive simulations
5. **Deployment Study**: Real-world implementation in campus health setting

---

## Research Contributions

This work contributes to three research areas:

### 1. Explainable AI (XAI)
- Novel application of counterfactuals + causal reasoning for personalization
- Methodology for combining multiple explainability techniques

### 2. Mental Health Informatics
- Framework for clinically-interpretable, AI-assisted risk assessment
- Evidence-based intervention recommendation system

### 3. Causal Inference
- Application of PC algorithm to mental health domain
- Domain-constrained causal discovery for clinical settings

---

## Publication Strategy

### Potential Venues

**Primary**: 
- *AISTATS*, *ICML* — Causal inference + ML
- *AmIA*, *MedInfo* — Health informatics
- *CHI*, *CSCW* — Human-computer interaction

**Domain-Specific**:
- *Psychiatric Services*, *Journal of Mental Health* — Clinical validation
- *Computers in Human Behavior* — Chatbot engagement

### Manuscript Components

1. **Introduction**: Motivation (limitations of prediction-only systems)
2. **Related Work**: XAI, causal discovery, intervention design
3. **Methodology**: Four phases with research rationale
4. **Evaluation**: Technical metrics + clinical expert review
5. **Results**: Findings on interpretability, personalization, feasibility
6. **Discussion**: Contributions, limitations, future work
7. **Appendix**: Code snippets, causal graphs, sample interventions

---

## Code Availability & Reproducibility

All code is modular and documented:

```
counterfactual_engine.py   — DiCE-based explanations (Phase 1)
causal_discovery.py         — PC algorithm + Bayesian Networks (Phase 2)
intervention_engine.py      — Rule-based personalization (Phase 3)
explainability_manager.py   — Orchestration & caching (Integration)
app.py                      — Streamlit dashboard + chatbot (Phase 4)
```

**Reproducibility**:
- Requirements listed in `requirements_causal.txt`
- Configuration options documented
- Example notebooks in `QUICK_START.md`
- Results cached as JSON for audit trail

---

## Conclusion

This causal explainability system represents a **shift from prediction-centric to explanation-centric AI** for mental health support. By combining:

1. **Counterfactuals** (what must change?)
2. **Causal discovery** (why does it matter?)
3. **Evidence-based interventions** (what can you do?)
4. **Personalized chatbot** (how do we support you?)

We create a system that is both **technically sound** (causal reasoning) and **clinically useful** (actionable recommendations).

The research questions focus on validating that these technical innovations actually improve user outcomes and satisfaction in a real-world student support context.

---

**Authors**: [Your Name]  
**Institution**: [Your University]  
**Date**: December 2024  
**Version**: 1.0
