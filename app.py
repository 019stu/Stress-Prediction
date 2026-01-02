import os
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai  # ✅ Gemini import
import json
import warnings
from typing import Optional

# Backend client for authentication
from backend_client import BackendClient

# Explainability modules (Phase 1-4)
try:
    from explainability_manager import create_manager
    EXPLAINABILITY_AVAILABLE = True
except ImportError:
    EXPLAINABILITY_AVAILABLE = False
    print("⚠️ Explainability modules not fully configured. Advanced features may be limited.")

# --------------------------------------------
# Streamlit Config (must be first Streamlit call)
# --------------------------------------------
st.set_page_config(
    page_title="Student Mental Health Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------
# Load environment variables
# --------------------------------------------
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")
# Avoid echoing key status in the UI; log to server console instead
print("GEMINI_API_KEY loaded:", bool(gemini_key))

if not gemini_key:
    st.error("❌ GEMINI_API_KEY not found. Please check your .env file.")
else:
    genai.configure(api_key=gemini_key)

 

# --------------------------------------------
# Model Setup
# --------------------------------------------
feature_names = [
    "anxiety_level", "self_esteem", "mental_health_history", "depression",
    "headache", "blood_pressure", "sleep_quality", "breathing_problem",
    "noise_level", "living_conditions", "safety", "basic_needs",
    "academic_performance", "study_load", "teacher_student_relationship",
    "future_career_concerns", "social_support", "peer_pressure",
    "extracurricular_activities", "bullying",
]
class_mapping = {0: "Low", 1: "Moderate", 2: "High"}


@st.cache_resource
def load_assets():
    try:
        return joblib.load("balanced_stress_model.pkl")
    except FileNotFoundError:
        st.error("❌ Model file not found! Place 'balanced_stress_model.pkl' next to this script.")
        st.stop()


@st.cache_resource
def load_explainability_manager():
    """Load the explainability manager (causal, counterfactual, interventions)."""
    if EXPLAINABILITY_AVAILABLE:
        try:
            return create_manager(
                model_path="balanced_stress_model.pkl",
                dataset_path="StressLevelDataset.csv",
                cache_dir="explainability_cache",
            )
        except Exception as e:
            warnings.warn(f"Explainability manager failed to initialize: {e}")
            return None
    return None


# --------------------------------------------
# Helper Functions
# --------------------------------------------
def stress_chip(label: str):
    emoji = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(label, "⚪")
    return f"{emoji} **{label} Stress**"


def create_stress_gauge(pred, label, conf):
    percent = float(conf)
    if label == "Low":
        needle = percent * 33
    elif label == "Moderate":
        needle = 33 + percent * 33
    else:
        needle = 66 + percent * 34
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=needle,
        # Remove confidence percent from title
        title={"text": f"{label} Stress"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563eb"},
            "steps": [
                {"range": [0, 33], "color": "#d1fae5"},
                {"range": [33, 66], "color": "#fef3c7"},
                {"range": [66, 100], "color": "#fee2e2"},
            ],
        },
    ))
    fig.update_layout(height=300, margin=dict(l=16, r=16, t=40, b=16))
    return fig


def create_risk_radar(inputs):
    anxiety = inputs.get("anxiety_level", 5) / 10
    depression = inputs.get("depression", 5) / 10
    self_esteem_inv = (15 - inputs.get("self_esteem", 8)) / 15
    sleep_inv = (6 - inputs.get("sleep_quality", 3)) / 5
    social_inv = (6 - inputs.get("social_support", 3)) / 5
    activities_inv = (6 - inputs.get("extracurricular_activities", 3)) / 5
    acad_inv = (6 - inputs.get("academic_performance", 3)) / 5
    study = inputs.get("study_load", 3) / 5
    future = inputs.get("future_career_concerns", 3) / 5
    mental = np.clip(np.mean([anxiety, depression, self_esteem_inv]), 0, 1)
    lifestyle = np.clip(np.mean([sleep_inv, social_inv, activities_inv]), 0, 1)
    academic = np.clip(np.mean([acad_inv, study, future]), 0, 1)
    values = [mental*10, lifestyle*10, academic*10]
    values.append(values[0])
    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=["Mental", "Lifestyle", "Academic", "Mental"],
        fill="toself",
        fillcolor="rgba(37,99,235,0.13)",
        line=dict(color="#2563eb", width=2),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=False,
        height=420,
        margin=dict(l=16, r=16, t=24, b=16),
    )
    return fig


def describe_risk_drivers(inputs: dict) -> str:
    """Return a concise, actionable description of risk drivers based on inputs.

    We summarize three domains (Mental, Lifestyle, Academic), then highlight
    the top contributing factors and suggest next steps. Scores are normalized
    to 0–1 where higher means more risk.
    """
    # Normalize to risk (higher = more risk)
    anxiety = inputs.get("anxiety_level", 5) / 10.0
    depression = inputs.get("depression", 5) / 10.0
    self_esteem_risk = 1.0 - (inputs.get("self_esteem", 8) / 15.0)

    sleep_risk = 1.0 - (inputs.get("sleep_quality", 3) / 5.0)
    social_risk = 1.0 - (inputs.get("social_support", 3) / 5.0)
    activities_risk = 1.0 - (inputs.get("extracurricular_activities", 3) / 5.0)

    academics_risk = 1.0 - (inputs.get("academic_performance", 3) / 5.0)
    study_risk = inputs.get("study_load", 3) / 5.0
    future_risk = inputs.get("future_career_concerns", 3) / 5.0

    mental = float(np.clip(np.mean([anxiety, depression, self_esteem_risk]), 0, 1))
    lifestyle = float(np.clip(np.mean([sleep_risk, social_risk, activities_risk]), 0, 1))
    academic = float(np.clip(np.mean([academics_risk, study_risk, future_risk]), 0, 1))

    def badge(score: float) -> str:
        if score < 0.34:
            return "🟢 low"
        if score < 0.67:
            return "🟡 moderate"
        return "🔴 high"

    # Rank individual factors (name -> risk score, direction text)
    factors = {
        "Anxiety": (anxiety, "Higher anxiety can heighten stress reactivity."),
        "Depression": (depression, "Low mood can drain motivation and energy."),
        "Self-esteem": (self_esteem_risk, "Lower self-esteem can amplify negative self-talk."),
        "Sleep": (sleep_risk, "Poor sleep undermines mood, focus, and recovery."),
        "Social support": (social_risk, "Limited support can make stress feel heavier."),
        "Activities": (activities_risk, "Less recreation reduces balance and recovery."),
        "Academic performance": (academics_risk, "Struggles may increase worry and pressure."),
        "Study load": (study_risk, "Heavier workload increases strain and fatigue."),
        "Career concerns": (future_risk, "Uncertainty about the future can sustain stress."),
    }
    top = sorted(factors.items(), key=lambda x: x[1][0], reverse=True)[:3]

    # Action suggestions per domain
    mental_actions = "- 5-minute breathing or grounding twice a day\n- Short check-ins with a friend or mentor\n- Capture one ‘small win’ daily to balance self-talk"
    lifestyle_actions = "- Target a consistent sleep window and wind-down routine\n- Schedule one enjoyable activity each day\n- Light movement (10–15 min walk/stretch) between study blocks"
    academic_actions = "- Break tasks into 25–50 min focus blocks with short breaks\n- Start with the smallest actionable step to reduce inertia\n- Ask for clarity or support early (office hours, peers)"

    md = []
    md.append("### What these drivers mean")
    md.append(
        f"- Mental: {badge(mental)} — combines anxiety, mood, and self-esteem.\n"
        f"- Lifestyle: {badge(lifestyle)} — reflects sleep, social support, and recreation.\n"
        f"- Academic: {badge(academic)} — includes performance, workload, and career concerns."
    )
    md.append("")
    md.append("### Top factors influencing your score")
    for name, (score, note) in top:
        level = badge(score).split(" ")[1]  # low/moderate/high (emoji stripped)
        md.append(f"- {name}: {badge(score)} — {note}")

    md.append("")
    md.append("### What you can do next")
    md.append("- Mental focus:\n" + mental_actions)
    md.append("- Lifestyle focus:\n" + lifestyle_actions)
    md.append("- Academic focus:\n" + academic_actions)

    md.append("")
    md.append("_Tip: Small, consistent changes beat big, unsustainable ones. Aim for 1–2 actions this week._")
    return "\n\n".join(md)


def generate_personalized_advice(pred, inputs):
    if pred == 0:
        return "🌟 You're doing great! Maintain your healthy habits and support others."
    elif pred == 1:
        return "💡 Moderate stress — Improve sleep, take short breaks, and connect socially."
    else:
        return "🚨 High stress — Reach out for help, talk to a counselor, and focus on recovery."


# --------------------------------------------
# ============================================================================
# PHASE 4: Enhanced Chatbot with Causal Explainability
# ============================================================================

def get_personalized_causal_insights(student_data: pd.DataFrame, explainability_mgr) -> str:
    """
    Generate causal insights to augment chatbot responses.
    
    Combines:
    1. Counterfactual: "What minimal changes would reduce stress?"
    2. Causal paths: "Why do these changes matter?"
    3. Interventions: "What actions can you take?"
    """
    if not EXPLAINABILITY_AVAILABLE or explainability_mgr is None:
        return ""
    
    try:
        # Get comprehensive explanation
        explanation = explainability_mgr.explain_instance(
            student_data,
            student_id="ChatSession",
            save_results=False,
        )
        
        # Extract actionable insights
        insights = []
        
        # 1. Counterfactual insights
        if explanation.get("counterfactuals") and explanation["counterfactuals"].get("counterfactuals"):
            cf = explanation["counterfactuals"]["counterfactuals"][0]
            insights.append("**What could shift things:**")
            for feat, info in cf.get("changes", {}).items():
                feat_name = feat.replace("_", " ").title()
                magnitude = info["change_magnitude"]
                direction = info["direction"]
                insights.append(f"- {feat_name} ({direction} by ~{magnitude:.1f})")
        
        # 2. Intervention recommendations
        if explanation.get("interventions"):
            interventions = explanation["interventions"]
            if interventions.get("recommended_actions"):
                insights.append("\n**Key actions:**")
                for action in interventions["recommended_actions"][:3]:
                    insights.append(f"- {action}")
        
        return "\n".join(insights) if insights else ""
    
    except Exception as e:
        print(f"[Causal Insights] Error: {e}")
        return ""


def get_stress_related_reply_enhanced(
    user_input: str,
    student_data: Optional[pd.DataFrame] = None,
    explainability_mgr=None,
) -> str:
    """
    Enhanced stress-related chatbot with causal explainability.
    
    Integrates:
    - Existing empathy and stress focus
    - Counterfactual explanations
    - Personalized intervention recommendations
    """
    stress_keywords = [
        "stress", "anxiety", "depression", "pressure", "tension", "mental", "emotion",
        "panic", "worry", "fear", "sad", "overthink", "nervous", "fatigue", "burnout",
        "angry", "anger", "frustrated", "overwhelmed", "exhausted", "cry", "lonely",
        "cope", "coping", "manage", "handling", "relieve", "reduce", "lower", "avoid",
        "prevent", "release", "control", "recover", "healing", "relax", "calm", "peace",
        "mindfulness", "breathe", "meditation", "self-care", "therapy", "counseling",
        "motivated", "focus", "confidence", "mind", "positive", "support",
        "exam", "study", "sleep", "break", "workload", "deadline", "job", "college",
        "school", "relationship", "family", "friends", "isolation", "career",
        "future", "health", "failure", "performance", "time",
        "help", "tips", "advice", "suggestion", "improve", "better", "avoid this",
        "control this", "how to deal", "how to handle", "how to reduce", "how to manage",
        "what to do", "how can I", "give me", "recommend", "ways to", "solution"
    ]
    
    previous_messages = [msg for role, msg in st.session_state.chat_history[-3:]]
    context_related = any(any(k in m.lower() for k in stress_keywords) for m in previous_messages)

    if not any(k in user_input.lower() for k in stress_keywords) and not context_related:
        return (
            "🤖 I can only talk about **stress, anxiety, emotions, mental health, self-care, "
            "and ways to cope or feel better.** Could you ask something related to those topics?"
        )

    try:
        model_gemini = genai.GenerativeModel("models/gemini-2.5-flash")
        
        # Build context for Gemini
        context_str = ""
        if student_data is not None and explainability_mgr is not None:
            causal_insights = get_personalized_causal_insights(student_data, explainability_mgr)
            if causal_insights:
                context_str = f"\n\nPersonal context to incorporate:\n{causal_insights}"
        
        prompt = f"""
        You are a compassionate, personalized assistant that helps students manage stress, anxiety,
        and emotional wellbeing. {context_str}

        Response guidelines (format tightly):
        - Line 1: empathetic, 1 short sentence.
        - Lines 2-4: bullet list ("- ") with 2-3 concrete actions; if context is available, include 1-2 actions from it.
        - Keep total output under 5 lines; no long paragraphs.
        - If user says "this" or "it", assume it's about stress or emotions.
        - Avoid medical/diagnostic claims. Encourage counseling if serious.
        - Frame suggestions positively and compassionately.

        User said: "{user_input}"
        """
        response = model_gemini.generate_content(prompt)
        return response.text if hasattr(response, "text") else str(response)
    except Exception as e:
        return f"⚠️ Error generating response: {e}"


# Legacy function (for backward compatibility)
def get_stress_related_reply(user_input):
    """Original chatbot function (non-personalized)."""
    return get_stress_related_reply_enhanced(user_input, None, None)


# ============================================================================
# LOGIN / AUTHENTICATION
# ============================================================================
def show_login_page():
    """Display login/signup page."""
    if "backend_client" not in st.session_state:
        st.session_state.backend_client = BackendClient("http://localhost:8000")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title("🎓 Student Mental Health Predictor")
        st.markdown("---")
        
        auth_tab, signup_tab = st.tabs(["Login", "Sign Up"])
        
        # LOGIN TAB
        with auth_tab:
            st.subheader("Login")
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            
            if st.button("Login", use_container_width=True, key="login_btn"):
                if not username or not password:
                    st.error("❌ Username and password required")
                else:
                    try:
                        result = st.session_state.backend_client.login(username, password)
                        st.session_state.authenticated = True
                        st.session_state.username = result["username"]
                        st.session_state.user_id = result["user_id"]
                        st.success(f"✅ Logged in as {result['username']}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Login failed: {str(e)}")
        
        # SIGNUP TAB
        with signup_tab:
            st.subheader("Create Account")
            email = st.text_input("Email", key="signup_email")
            username = st.text_input("Username", key="signup_username")
            password = st.text_input("Password", type="password", key="signup_password")
            first_name = st.text_input("First Name (optional)", key="signup_first_name")
            last_name = st.text_input("Last Name (optional)", key="signup_last_name")
            
            if st.button("Create Account", use_container_width=True, key="signup_btn"):
                if not email or not username or not password:
                    st.error("❌ Email, username, and password required")
                else:
                    try:
                        result = st.session_state.backend_client.signup(
                            email, username, password, first_name, last_name
                        )
                        st.success(f"✅ Account created! Please login.")
                    except Exception as e:
                        st.error(f"❌ Signup failed: {str(e)}")


# ============================================================================
# Main App
# ============================================================================
def main():
    # Initialize session state
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "username" not in st.session_state:
        st.session_state.username = None
    if "user_id" not in st.session_state:
        st.session_state.user_id = None
    
    # Show login if not authenticated
    if not st.session_state.authenticated:
        show_login_page()
        return
    
    # LOGGED IN - SHOW MAIN APP
    model = load_assets()

    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Sidebar with logout
    st.sidebar.write(f"👤 **{st.session_state.username}**")
    if st.sidebar.button("🚪 Logout"):
        st.session_state.authenticated = False
        st.session_state.username = None
        st.session_state.user_id = None
        st.session_state.backend_client.logout()
        st.rerun()

    st.title("🎓 Student Mental Health Predictor")

    tab_assess, tab_risk, tab_history, tab_resources, tab_chat = st.tabs(
        ["Assessment", "Risk Drivers", "History", "Resources", "Chatbot"]
    )

    # -------- Assessment Tab --------
    with tab_assess:
        st.header("Your Information")
        with st.form("form"):
            anxiety = st.slider("Anxiety Level", 0, 10, 5)
            self_esteem = st.slider("Self-Esteem", 0, 15, 8)
            depression = st.slider("Depression", 0, 10, 5)
            sleep = st.slider("Sleep Quality", 1, 5, 3)
            social = st.slider("Social Support", 1, 5, 3)
            activities = st.slider("Extracurricular Activities", 1, 5, 3)
            academics = st.slider("Academic Performance", 1, 5, 3)
            study = st.slider("Study Load", 1, 5, 3)
            future = st.slider("Future Career Concerns", 1, 5, 3)
            submit = st.form_submit_button("🔍 Analyze My Stress Level")

        if submit:
            data = {f: 3 for f in feature_names}
            data.update({
                "anxiety_level": anxiety,
                "self_esteem": self_esteem,
                "depression": depression,
                "sleep_quality": sleep,
                "social_support": social,
                "extracurricular_activities": activities,
                "academic_performance": academics,
                "study_load": study,
                "future_career_concerns": future,
            })
            
            # Save to backend if authenticated
            if st.session_state.get("authenticated") and "backend_client" in st.session_state:
                try:
                    backend_result = st.session_state.backend_client.predict_stress(
                        features=data,
                        include_explainability=EXPLAINABILITY_AVAILABLE
                    )
                    
                    # Use backend result
                    st.session_state.last_result = {
                        "timestamp": backend_result["timestamp"],
                        "prediction": backend_result["prediction"],
                        "label": backend_result["label"],
                        "confidence": backend_result["confidence"],
                        "inputs": backend_result["features"],
                        "assessment_id": backend_result["id"],
                        "counterfactuals": backend_result.get("counterfactuals"),
                        "interventions": backend_result.get("interventions"),
                    }
                    st.success("✅ Assessment saved to your account!")
                    
                except Exception as e:
                    st.warning(f"⚠️ Could not save to backend: {e}. Using local prediction.")
                    # Fallback to local prediction
                    df = pd.DataFrame([data], columns=feature_names)
                    pred = int(model.predict(df)[0])
                    label = class_mapping[pred]
                    conf = float(model.predict_proba(df)[0][pred]) if hasattr(model, "predict_proba") else 0
                    st.session_state.last_result = {
                        "timestamp": datetime.now(),
                        "prediction": pred,
                        "label": label,
                        "confidence": conf,
                        "inputs": data,
                    }
            else:
                # No backend - local prediction only
                df = pd.DataFrame([data], columns=feature_names)
                pred = int(model.predict(df)[0])
                label = class_mapping[pred]
                conf = float(model.predict_proba(df)[0][pred]) if hasattr(model, "predict_proba") else 0
                st.session_state.last_result = {
                    "timestamp": datetime.now(),
                    "prediction": pred,
                    "label": label,
                    "confidence": conf,
                    "inputs": data,
                }
            
            # Add to local history for session continuity
            st.session_state.history.append(st.session_state.last_result)

        if st.session_state.last_result:
            lr = st.session_state.last_result
            st.subheader(f"Assessment Summary: {stress_chip(lr['label'])}")
            fig = create_stress_gauge(lr["prediction"], lr["label"], lr["confidence"])
            # Center align the gauge by placing it in the middle column
            left, center, right = st.columns([1, 2, 1])
            with center:
                st.plotly_chart(fig, use_container_width=True)
            st.markdown(generate_personalized_advice(lr["prediction"], lr["inputs"]))
        else:
            st.info("Fill the form to analyze stress.")

    # -------- Risk Tab --------
    with tab_risk:
        if st.session_state.last_result:
            radar_fig = create_risk_radar(st.session_state.last_result["inputs"])
            l, c, r = st.columns([1, 2, 1])
            with c:
                st.plotly_chart(radar_fig, use_container_width=True)
                st.markdown(describe_risk_drivers(st.session_state.last_result["inputs"]))
        else:
            st.info("Run an assessment first.")

    # -------- History Tab --------
    with tab_history:
        st.header("Your History")
        
        # Load from backend if authenticated
        display_history = st.session_state.history
        if st.session_state.get("authenticated") and "backend_client" in st.session_state:
            try:
                backend_history = st.session_state.backend_client.get_history(limit=50)
                if backend_history and "assessments" in backend_history:
                    # Convert backend format to display format
                    display_history = [
                        {
                            "timestamp": datetime.fromisoformat(a["timestamp"]),
                            "prediction": a["prediction"],
                            "label": a["label"],
                            "confidence": a["confidence"],
                            "inputs": a["features"],
                        }
                        for a in backend_history["assessments"]
                    ]
                    st.caption(f"📊 Showing {len(display_history)} assessments from your account")
            except Exception as e:
                st.warning(f"⚠️ Could not load history from backend: {e}")
        
        if display_history:
            hist_df = pd.DataFrame(display_history).sort_values("timestamp")

            # Labeled timeline + quick stats
            col_left, col_right = st.columns([2, 1], gap="large")
            with col_left:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=hist_df["timestamp"],
                        y=hist_df["prediction"],
                        mode="lines+markers",
                        line=dict(color="#2563eb", width=2),
                        marker=dict(size=6),
                        name="Stress level",
                    )
                )
                fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["Low", "Moderate", "High"])
                fig.update_layout(height=340, margin=dict(l=16, r=16, t=16, b=16), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            with col_right:
                total = len(hist_df)
                last_row = hist_df.iloc[-1]
                st.metric("Total assessments", total)
                # Change vs previous assessment (class delta)
                if total >= 2:
                    prev_row = hist_df.iloc[-2]
                    delta = int(last_row["prediction"]) - int(prev_row["prediction"])
                    delta_str = f"{delta:+d} class"
                else:
                    delta_str = "—"
                st.metric("Latest label", str(last_row["label"]), delta=delta_str)

                # Distribution summary by label
                counts = hist_df["label"].value_counts()
                st.markdown("**Distribution**")
                st.markdown(
                    "\n".join(
                        [f"- {lbl}: {counts.get(lbl, 0)}" for lbl in ["Low", "Moderate", "High"]]
                    )
                )

            st.markdown("---")
            st.subheader("Recent results")
            small_df = hist_df[["timestamp", "label", "prediction"]].copy()
            small_df.rename(columns={"prediction": "class (0=Low,1=Mod,2=High)"}, inplace=True)
            st.dataframe(small_df.tail(5), use_container_width=True, hide_index=True)

            # Actions: download & reset
            dl_col, reset_col = st.columns([1, 1])
            with dl_col:
                st.download_button(
                    "⬇️ Download full history (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="stress_assessment_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with reset_col:
                if st.button("🧹 Reset history", use_container_width=True):
                    st.session_state.history = []
                    st.session_state.last_result = None
                    st.success("History cleared. Run a new assessment to start fresh.")

            # Short interpretation guide
            st.markdown("""
            #### How to read this
            - The timeline shows how your stress class changed over time (0 = Low, 1 = Moderate, 2 = High).
            - Aim for stability or downward trends. Occasional spikes are normal—look for overall patterns.
            - Use the distribution to see which level you’re in most often; that’s your baseline.
            - If the latest label increased, revisit sleep, study pacing, and support. If it decreased, note what helped.
            """)
        else:
            st.info("No history yet. Run at least one assessment to see your timeline and insights.")

    # -------- Resources Tab --------
    with tab_resources:
        st.header("🌟 Helpful Resources & Support")
        st.markdown("<style>\n"
            ".resource-card {\n"
            "  background: #f3f4f6; border-radius: 12px; padding: 1.2em 1em; margin-bottom: 1.2em; box-shadow: 0 2px 8px #0001;\n"
            "  display: flex; align-items: flex-start; gap: 1em;\n"
            "}"
            ".resource-icon { font-size: 2em; margin-right: 0.5em; }"
            ".resource-title { font-weight: 600; font-size: 1.1em; margin-bottom: 0.2em; color: #111827; }"
            ".resource-desc { color: #374151; font-size: 0.98em; margin-bottom: 0.2em; }"
            ".resource-link a { color: #2563eb; text-decoration: underline; font-weight: 500; }"
            "</style>", unsafe_allow_html=True)

        resources = [
            {
                "icon": "🏫",
                "title": "University Counseling Services",
                "desc": "Free, confidential support for students. Book an appointment or drop in for advice on stress, anxiety, or academic pressure.",
                "link": "https://example.com",
                "link_text": "Visit Counseling Center"
            },
            {
                "icon": "📞",
                "title": "Crisis Text Line (US)",
                "desc": "Text HOME to 741741 to connect with a trained counselor 24/7 for urgent emotional support.",
                "link": "https://www.crisistextline.org/",
                "link_text": "Learn More"
            },
            {
                "icon": "☎️",
                "title": "National Lifeline (US)",
                "desc": "Call 988 for immediate help in a mental health crisis. Available nationwide, confidential, and free.",
                "link": "https://988lifeline.org/",
                "link_text": "Lifeline Info"
            },
            {
                "icon": "🧘",
                "title": "Self-Care & Mindfulness",
                "desc": "Try guided breathing, meditation, or journaling. Apps like Headspace and Calm offer free student plans.",
                "link": "https://www.headspace.com/student-plan",
                "link_text": "Headspace Student Plan"
            },
            {
                "icon": "📚",
                "title": "Study Support & Tutoring",
                "desc": "Academic help, study groups, and tutoring can reduce stress. Check your university’s learning center for free resources.",
                "link": "https://www.khanacademy.org/",
                "link_text": "Khan Academy"
            },
        ]

        for r in resources:
            st.markdown(f"""
                <div class='resource-card'>
                  <div class='resource-icon'>{r['icon']}</div>
                  <div>
                    <div class='resource-title'>{r['title']}</div>
                    <div class='resource-desc'>{r['desc']}</div>
                    <div class='resource-link'><a href='{r['link']}' target='_blank'>{r['link_text']}</a></div>
                  </div>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div style='background:#fee2e2;border-radius:10px;padding:1em 1em;margin-top:1em;'>
        <b>Disclaimer:</b> This tool is for self-awareness and education only. It is <b>not</b> a substitute for professional medical advice, diagnosis, or treatment.<br>
        If you are experiencing a mental health emergency, contact local emergency services or a crisis hotline immediately.
        </div>
        """, unsafe_allow_html=True)

    # -------- Chatbot Tab --------
    with tab_chat:
        st.header("💬 AI Chatbot")
        st.markdown("Ask anything related to **stress, coping, anxiety, emotions, or mental wellbeing.**")
        
        # Load explainability manager for personalized responses
        explainability_mgr = load_explainability_manager() if EXPLAINABILITY_AVAILABLE else None
        
        # Info about personalization
        if explainability_mgr:
            st.info(
                "🧠 **Personalized Mode Active** — Your responses are tailored using causal insights, "
                "counterfactual explanations, and personalized interventions."
            )

        # Display chat history
        for role, msg in st.session_state.chat_history:
            if role == "user":
                st.markdown(f"🧍 **You:** {msg}")
            else:
                st.markdown(f"🤖 **Bot:** {msg}")

        # --- Callback to handle send safely ---
        def send_message():
            user_msg = st.session_state.chat_input.strip()
            if user_msg:
                st.session_state.chat_history.append(("user", user_msg))
                
                # Use enhanced chatbot if explainability is available and we have recent assessment
                if explainability_mgr and st.session_state.last_result:
                    # Prepare student data for personalization
                    student_data = pd.DataFrame([st.session_state.last_result["inputs"]], columns=feature_names)
                    bot_reply = get_stress_related_reply_enhanced(
                        user_msg,
                        student_data=student_data,
                        explainability_mgr=explainability_mgr,
                    )
                else:
                    # Fallback to standard reply
                    bot_reply = get_stress_related_reply(user_msg)
                
                st.session_state.chat_history.append(("bot", bot_reply))
                st.session_state.chat_input = ""  # ✅ safe inside callback

        # --- Input + Send layout (Send below input) ---
        user_input = st.text_input(
            "Type your message here:",
            key="chat_input",
            placeholder="Type your message...",
        )
        st.button("Send", on_click=send_message, use_container_width=True)


# --------------------------------------------
# Run App
# --------------------------------------------
if __name__ == "__main__":
    main()
