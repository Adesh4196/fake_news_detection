import streamlit as st
import joblib

st.title("📰 Fake News Detection System")

model = joblib.load("models/linear_svc_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

user_input = st.text_area("Enter news text:")

if st.button("Check"):
    if user_input.strip():
        input_data = vectorizer.transform([user_input])
        prediction = model.predict(input_data)[0]
        label = "Real News ✅" if prediction == 1 else "Fake News ❌"
        st.subheader(label)
    else:
        st.warning("Please enter some text!")
