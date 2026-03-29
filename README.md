# 🧠 Holistic Mental Health & Lifestyle AI

An NLP-powered project that analyzes sentiment in journal entries and visualizes the impact of social media habits on mental well-being.

## 🚀 Overview
This project combines **Natural Language Processing (NLP)** and **Data Science** to provide a 360-degree view of mental health. It uses a custom-trained model to detect moods and a dashboard to analyze lifestyle factors like sleep and screen time.

## 📊 Key Insights: Social Media vs. Happiness
Using the *Social Media Balance Dataset*, we discovered a specific "Happiness Ceiling" on certain platforms:
* **Instagram Trends:** Our analysis shows a median happiness score capped at **8.0**, largely due to a high negative correlation with excessive screen time and lower sleep quality.
* **Predictive Trends:** The dashboard includes a regression analysis proving that as daily screen time increases, stress levels follow a predictable upward trend.

## 🛠️ Features
* **Real-time Mood Detection:** Classifies text into categories (Anxiety, Depression, Neutral, etc.) using HuggingFace Transformers.
* **Interactive Dashboard:** Visualizes lifestyle correlations using Seaborn and Matplotlib.
* **Gradio UI:** A user-friendly interface for inputting journal entries and receiving mental health diagnostics.

## 💻 How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
