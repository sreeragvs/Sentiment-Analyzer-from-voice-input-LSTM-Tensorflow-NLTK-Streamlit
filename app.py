import streamlit as st
import speech_recognition as sr
import numpy as np
import tensorflow as tf
import joblib
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk
import re
from nltk.corpus import stopwords

# ---------------------------
# FIX NLTK LOADING
# ---------------------------
def get_stopwords():
    try:
        return set(stopwords.words("english"))
    except:
        nltk.download("stopwords")
        return set(stopwords.words("english"))

stop_words = get_stopwords()

nltk.download("punkt")

# ---------------------------
# Load LSTM model & tokenizer
# ---------------------------
model = tf.keras.models.load_model("sentiment_lstm.keras")
tokenizer = joblib.load("tokenizer.joblib")

max_len = 100

# ---------------------------
# Preprocessing function
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    return " ".join(tokens)

def predict_sentiment(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding='post')
    prob = model.predict(padded)[0][0]

    sentiment = "Positive" if prob > 0.6 else "Negative" if prob < 0.4 else "Neutral"
    return sentiment, float(prob)

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🎙️ Speech-to-Sentiment Analyzer (LSTM Powered)")

st.write("Speak something and let the LSTM judge your emotional stability! 😄")

if st.button("🎤 Record Audio"):
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.write("Listening... Speak now!")
        audio = r.listen(source)

    try:
        text = r.recognize_google(audio)
        st.success(f"Transcribed Text: {text}")

        sentiment, prob = predict_sentiment(text)

        st.subheader("Sentiment Result")
        st.write(f"**Sentiment:** {sentiment}")
        st.write(f"**Confidence:** {prob:.2f}")

    except Exception as e:
        st.error("Could not process audio. Error: " + str(e))
