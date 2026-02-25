import streamlit as st
from main import process_csv, generate_recommendation

st.title("🎵 Mood-Based Song Recommender (RAG + Gemini)")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:
    if st.button("Process Songs"):
        with st.spinner("Processing songs..."):
            process_csv(uploaded_file)
        st.success("Songs processed successfully!")

st.divider()

# User mood input
user_mood = st.text_input("Enter your mood (e.g., sad, romantic, energetic):")

if st.button("Get Recommendations"):
    if user_mood:
        with st.spinner("Retrieving songs..."):
            result = generate_recommendation(user_mood)
        st.write("### 🎶 Recommended Songs:")
        st.write(result)
    else:
        st.warning("Please enter your mood.")