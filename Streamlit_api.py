import streamlit as st
import joblib
import re
import pandas as pd
from datetime import datetime
from api_handler import generate_motivational_response

# Load model and vectorizer
model = joblib.load('logistic_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Clean input text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# App UI
st.set_page_config(page_title="Mental Health Companion")
st.title("Mental Health Support Chatbot")
st.write("Share your thoughts. We’re here for you.")

# Parameters
risk_threshold = 0.5
last_n_posts = 5
min_risky_count = 1

# Session state initialization
if "post_log" not in st.session_state:
    st.session_state.post_log = pd.DataFrame(columns=["timestamp", "post", "probability"])

# Input box
user_input = st.text_area("What's on your mind?", height=100)
if st.button("Submit"):
    if not user_input:
        st.warning("Please enter something before submitting.")
    else:
        # Preprocess and predict
        cleaned_input = clean_text(user_input)
        vectorized_input = vectorizer.transform([cleaned_input])
        prediction_proba = model.predict_proba(vectorized_input)[:, 1][0]

        # Create new entry
        new_entry = pd.DataFrame([{
            "timestamp": datetime.now(),
            "post": user_input,
            "probability": prediction_proba
        }])

        # maintain a sliding window of last 5 posts
        st.session_state.post_log = pd.concat([st.session_state.post_log, new_entry], ignore_index=True)
        if len(st.session_state.post_log) > last_n_posts:
            st.session_state.post_log = st.session_state.post_log.tail(last_n_posts).reset_index(drop=True)

        # Analyze last 5 posts
        recent_posts = st.session_state.post_log
        risky_count = (recent_posts["probability"] >= risk_threshold).sum()
        safe_count = (recent_posts["probability"] < risk_threshold).sum()

        # Always show detailed recent posts analysis
        st.markdown("### 🧾 Recent Post Analysis")
        st.write(f"- Total posts analyzed: {len(recent_posts)}")
        st.write(f"- Negative (risky) posts (≥ {risk_threshold}): {risky_count}")
        st.write(f"- Positive (safe) posts (< {risk_threshold}): {safe_count}")
        
        # Display the recent posts and their probabilities
        st.markdown("#### 🔍 Recent Posts and Their Probabilities:")
        st.dataframe(recent_posts[["post", "probability"]].rename(
            columns={"post": "User Input", "probability": "Risk Probability"}))

        # Motivation logic
        if prediction_proba >= 0.9:
            # High risk post -> immediate response
            response = generate_motivational_response(user_input)
            st.subheader("Supportive Message:")
            st.info(response)
        elif prediction_proba >= risk_threshold and risky_count > min_risky_count:
            # Current post is risky and overall count is high -> show message
            response = generate_motivational_response(user_input)
            st.subheader("Supportive Message:")
            st.info(response)
        else:
            # No message if current post is positive or risky count is low
            pass

