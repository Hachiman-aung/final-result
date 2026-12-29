import os
import pickle
import joblib
import requests
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Multi-Tool Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 2. Custom CSS & Modern UI Styling (With Active Tab Highlight)
# -----------------------------------------------------------------------------
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    div[data-testid="stAppDeployButton"] {
        display: none !important;
    }

    #MainMenu {
        visibility: hidden !important;
    }

    footer {
        visibility: hidden !important;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 3rem;
    }

    .hero-container {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #2563eb 100%);
        padding: 2.5rem 2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.4);
    }

    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
    }

    .status-card {
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 10px;
        font-size: 0.88rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .status-online {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .status-offline {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    /* ---------------------------------------------------------
       Tab Customization & Active Tab Highlighting
    --------------------------------------------------------- */
    button[data-baseweb="tab"] {
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
        border-radius: 10px !important;
        transition: all 0.2s ease-in-out !important;
        color: #64748b !important;
    }

    /* Active Tab Glow & Highlight */
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.4) !important;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease-in-out;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Model Loaders & Health Checks
# -----------------------------------------------------------------------------
FASTAPI_URL = "http://localhost:8000/api/chat"


def check_fastapi_status():
    """Check if local FastAPI backend server is responding."""
    try:
        res = requests.get("http://localhost:8000/docs", timeout=2)
        return res.status_code == 200
    except Exception:
        return False


@st.cache_resource
def load_local_semantic_models():
    intent_model = None
    semantic_db = None
    encoder = None

    if os.path.exists("semantic_db.pkl"):
        with open("semantic_db.pkl", "rb") as f:
            semantic_db = pickle.load(f)
        model_name = semantic_db.get("model_name", "all-MiniLM-L6-v2")
        encoder = SentenceTransformer(model_name)

    return semantic_db, encoder


@st.cache_resource
def load_intent_model():
    intent_model = None
    if os.path.exists("intent_model.pkl"):
        with open("intent_model.pkl", "rb") as f:
            intent_model = pickle.load(f)
    return intent_model


@st.cache_resource
def load_spam_models():
    spam_model = None
    spam_tfidf = None
    if os.path.exists("spam_model.pkl") and os.path.exists("tfidf_vectorizer.pkl"):
        spam_model = joblib.load("spam_model.pkl")
        spam_tfidf = joblib.load("tfidf_vectorizer.pkl")
    return spam_model, spam_tfidf


fastapi_online = check_fastapi_status()
semantic_db, encoder = load_local_semantic_models()
intent_model = load_intent_model()
spam_model, spam_tfidf = load_spam_models()

# -----------------------------------------------------------------------------
# 4. Sidebar System Status
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ System Status")
    st.caption("Model Health & Availability Check")
    st.markdown("---")

    # Local Semantic Model Check
    if semantic_db and encoder:
        st.markdown(
            '<div class="status-card status-online"><span>🧠 Local Vector DB</span><span>ONLINE</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="status-card status-offline"><span>🧠 Local Vector DB</span><span>OFFLINE</span></div>', unsafe_allow_html=True)

    # FastAPI Backend Check
    if fastapi_online:
        st.markdown(
            '<div class="status-card status-online"><span>⚡ FastAPI Server</span><span>ONLINE</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="status-card status-offline"><span>⚡ FastAPI Server</span><span>OFFLINE</span></div>', unsafe_allow_html=True)

    # Intent Model Check
    if intent_model:
        st.markdown(
            '<div class="status-card status-online"><span>🎯 Intent Model</span><span>ONLINE</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="status-card status-offline"><span>🎯 Intent Model</span><span>OFFLINE</span></div>', unsafe_allow_html=True)

    # Spam Model Check
    if spam_model and spam_tfidf:
        st.markdown(
            '<div class="status-card status-online"><span>📧 Spam Model</span><span>ONLINE</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="status-card status-offline"><span>📧 Spam Model</span><span>OFFLINE</span></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption(
        "🚀 **Platform:** Streamlit 1.x\n⚡ **Engine:** PyTorch, FastAPI & Scikit-Learn")

# -----------------------------------------------------------------------------
# 5. Header Banner
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">⚡ AI & Machine Learning Workspace</h1>
    <p class="hero-subtitle">Educational testbed comparing In-Memory Embeddings, REST API RAG, Intent Classification, and Spam Detection.</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 6. Main Content Tabs (4 Separate Tabs)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🧠 Local Semantic Search",
    "⚡ FastAPI AI Chat",
    "🎯 Intent Classifier",
    "📧 SMS Spam Detector"
])

# =============================================================================
# TAB 1: LOCAL IN-MEMORY SEMANTIC SEARCH (SentenceTransformers + Cosine Similarity)
# =============================================================================
with tab1:
    col_left, col_right = st.columns([3, 1])
    with col_left:
        st.subheader("🧠 Local In-Memory Semantic Search")
        st.caption(
            "🔍 **Architecture:** SentenceTransformers (`all-MiniLM-L6-v2`) + In-memory NumPy Cosine Similarity")
    with col_right:
        if st.button("🧹 Clear Chat", key="clear_local", use_container_width=True):
            st.session_state.local_messages = []
            st.rerun()

    if not semantic_db or not encoder:
        st.error(
            "⚠️ `semantic_db.pkl` is missing or invalid. Please train and export your database first.")
    else:
        if "local_messages" not in st.session_state:
            st.session_state.local_messages = []

        # Render chat history
        for msg in st.session_state.local_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(
            "Ask a question (Local In-Memory Search)...", key="input_local")

        if user_prompt:
            st.session_state.local_messages.append(
                {"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            # Compute similarity vectors in Python memory
            user_vector = encoder.encode([user_prompt])
            similarities = cosine_similarity(
                user_vector, semantic_db["embeddings"])[0]

            best_idx = np.argmax(similarities)
            best_score = float(similarities[best_idx])
            best_response = semantic_db["answers"][best_idx]
            matched_q = semantic_db["questions"][best_idx]
            category = semantic_db["categories"][best_idx]

            if best_score < 0.30:
                bot_reply = "I am not confident enough to answer that topic based on the local dataset. Try rephrasing your question."
            else:
                bot_reply = best_response

            with st.chat_message("assistant"):
                st.markdown(bot_reply)
                st.info(
                    f"🎯 **Matched Intent:** *\"{matched_q}\"*\n\n"
                    f"📂 **Category:** `{category}`  |  📊 **Similarity Score:** `{best_score:.1%}`"
                )

            st.session_state.local_messages.append(
                {"role": "assistant", "content": bot_reply})

# =============================================================================
# TAB 2: FASTAPI BACKEND CHATBOT (Qwen 2.5 + Postgres Vector Search)
# =============================================================================
with tab2:
    col_left, col_right = st.columns([3, 1])
    with col_left:
        st.subheader("⚡ FastAPI REST Service & LLM")
        st.caption(
            "🌐 **Architecture:** Streamlit Client ➔ FastAPI Endpoint ➔ PostgreSQL Vector Search ➔ Qwen 2.5")
    with col_right:
        if st.button("🧹 Clear Chat", key="clear_fastapi", use_container_width=True):
            st.session_state.api_messages = []
            st.rerun()

    if not fastapi_online:
        st.error(
            "⚠️ **FastAPI Server is Offline.** Start your backend with `uvicorn app.main:app --reload` on port 8000.")
    else:
        if "api_messages" not in st.session_state:
            st.session_state.api_messages = []

        # Render chat history
        for msg in st.session_state.api_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_prompt = st.chat_input(
            "Ask a question (FastAPI Backend)...", key="input_api")

        if user_prompt:
            st.session_state.api_messages.append(
                {"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Calling API endpoint..."):
                    try:
                        payload = {"message": user_prompt}
                        headers = {"x-customer-id": "ALFKI"}
                        response = requests.post(
                            FASTAPI_URL, json=payload, headers=headers, timeout=30)

                        if response.status_code == 200:
                            data = response.json()
                            bot_reply = data.get(
                                "response", "No response text received.")
                            detected_intent = data.get("intent", "UNKNOWN")
                            detected_lang = data.get("language", "en")

                            st.markdown(bot_reply)
                            st.info(
                                f"🎯 **Backend Intent:** `{detected_intent}` | 🌐 **Language:** `{detected_lang}`"
                            )

                            st.session_state.api_messages.append(
                                {"role": "assistant", "content": bot_reply})
                        else:
                            st.error(
                                f"Backend Error ({response.status_code}): {response.text}")
                    except Exception as e:
                        st.error(f"Failed to connect to FastAPI server: {e}")

# =============================================================================
# TAB 3: INTENT & TOPIC CLASSIFIER
# =============================================================================
with tab3:
    st.subheader("🎯 Query Intent & Topic Classifier")
    st.write("Uses TF-IDF feature extraction and machine learning to map user input into intent categories.")

    if not intent_model:
        st.error(
            "⚠️ `intent_model.pkl` missing. Please train and save your intent classifier.")
    else:
        st.write("**Try a sample prompt:**")
        sample_cols = st.columns(3)

        selected_sample = None
        if sample_cols[0].button("💻 Computer Joke"):
            selected_sample = "Tell me a funny joke about programming and computers"
        if sample_cols[1].button("🔑 Password Reset"):
            selected_sample = "How do I reset my account password?"
        if sample_cols[2].button("💳 Billing Question"):
            selected_sample = "Where can I download my latest payment invoice?"

        default_val = selected_sample if selected_sample else "Tell me a joke about computers"
        intent_input = st.text_input("Enter your query:", value=default_val)

        if st.button("🚀 Analyze Intent", type="primary"):
            if intent_input.strip() == "":
                st.warning("Please enter some text to classify.")
            else:
                prediction = intent_model.predict([intent_input])[0]
                probabilities = intent_model.predict_proba([intent_input])[0]
                classes = intent_model.classes_

                st.markdown("---")
                col_res1, col_res2 = st.columns([1, 2])

                with col_res1:
                    st.success(
                        f"### Predicted Domain\n# **{prediction.upper()}**")

                with col_res2:
                    st.subheader("Top Confidence Probabilities")
                    top_indices = np.argsort(probabilities)[::-1][:5]
                    for idx in top_indices:
                        cat_name = classes[idx]
                        prob = probabilities[idx]
                        st.write(f"**{cat_name.title()}** ({prob:.1%})")
                        st.progress(float(prob))

# =============================================================================
# TAB 4: SMS SPAM DETECTOR
# =============================================================================
with tab4:
    st.subheader("📧 Real-Time SMS Spam Detection")
    st.write("Evaluates text messages against trained TF-IDF classification vectors to identify phishing or spam.")

    if not spam_model or not spam_tfidf:
        st.warning(
            "⚠️ Spam models (`spam_model.pkl` / `tfidf_vectorizer.pkl`) not detected in this folder.")
    else:
        st.write("**Quick Test Samples:**")
        spam_samples = st.columns(2)

        sample_text_val = ""
        if spam_samples[0].button("📩 Load Sample Spam"):
            sample_text_val = "CONGRATULATIONS! You've won a $1000 Walmart Gift Card. Claim now at http://bit.ly/fake-link or call 800-555-0199"
        if spam_samples[1].button("💬 Load Sample Ham (Clean)"):
            sample_text_val = "Hey, are we still meeting for lunch at 12:30 today? Let me know!"

        spam_text = st.text_area(
            "Message Content:", value=sample_text_val, height=130, key="spam_input")

        if st.button("🔍 Scan Message", type="primary"):
            if spam_text.strip() == "":
                st.warning("Please enter or load a message to analyze.")
            else:
                input_vec = spam_tfidf.transform([spam_text])
                prediction = spam_model.predict(input_vec)

                st.markdown("---")
                if prediction[0] == 1:
                    st.error(
                        "🚨 **RESULT: SPAM DETECTED**\n\nThis message exhibits high-risk indicators typical of phishing or promotional spam.")
                else:
                    st.success(
                        "✅ **RESULT: LEGITIMATE MESSAGE (HAM)**\n\nThis message appears safe and clean.")

# -----------------------------------------------------------------------------
# 7. Footer
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption("⚡ AI Multi-Tool Dashboard • Educational Architecture Testbed")
