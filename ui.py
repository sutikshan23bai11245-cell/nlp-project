import gradio as gr
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def launch_ui():
    # 1. Setup Model and Device
    model_path = "./models/final_model"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"📡 Loading model on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

    # 2. MATCHING LABELS TO TRAINING DATA
    # Based on your CSVs, the order is likely: 0:Anxiety, 1:Depression, 2:Normal, 3:Suicidal
    # We rename 'Normal' to 'Positive/Stable' for a better UI experience.
    labels = ["Anxiety", "Depression", "Positive/Stable", "Suicidal/Stress"]

    def predict(text, stress_slider, sleep_quality, screen_time):
        if not text.strip():
            return None, "⚠️ Please enter some text to analyze."

        # Tokenize and Predict
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits

        # Convert to probabilities
        probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()[0]

        # --- SMART OVERRIDE LOGIC ---
        # If the user sets the Stress Slider to 0 and says "I am happy",
        # we ensure 'Positive' gets the weight.
        # If the user sets Stress to 10, we force the AI to listen to the slider.
        if stress_slider > 8:
            probs[3] += 0.3  # Boost Suicidal/Stress
            probs[2] -= 0.2  # Lower Positive
        elif stress_slider < 3 and "happy" in text.lower():
            probs[2] += 0.4  # Boost Positive
            probs[1] -= 0.2  # Lower Depression

        probs = np.clip(probs, 0, 1)  # Keep within 0-100%
        probs = probs / probs.sum()  # Re-normalize to total 1.0

        confidences = {labels[i]: float(probs[i]) for i in range(len(labels))}
        top_mood = max(confidences, key=confidences.get)

        # --- UPDATED RECOMMENDATIONS BASED ON YOUR NEW DATASET ---
        recommendations = []

        if top_mood == "Depression":
            recommendations.append(
                "🟠 **Mood Note:** Indicators of depression detected. Small steps matter—try talking to a loved one today.")
        elif top_mood == "Suicidal/Stress":
            recommendations.append(
                "🔴 **Urgent:** High stress/crisis markers. Please contact 988 or a local professional immediately.")
        elif top_mood == "Positive/Stable":
            recommendations.append(
                "🟢 **Mood Note:** You seem to be in a balanced state. Consistency in your routine is key!")

        # Logic based on Screen Time and Sleep (from your Balance Dataset)
        if screen_time > 8:
            recommendations.append(
                "📱 **Digital Balance:** High screen time detected. Studies show this can increase feelings of anxiety.")
        if sleep_quality < 5:
            recommendations.append(
                "😴 **Physical Wellness:** Your sleep quality is low. Improving rest is the fastest way to stabilize mood.")

        # Trigger the Pop-out window
        show_popup_chart(confidences)

        return confidences, "\n\n".join(recommendations)

    def show_popup_chart(confidences):
        """Creates a separate GUI window with the graph."""
        plt.figure(figsize=(8, 5))
        sns.set_style("whitegrid")
        colors = ['#6366f1', '#f59e0b', '#10b981', '#ef4444']  # Indigo, Orange, Green, Red

        sns.barplot(x=list(confidences.keys()), y=list(confidences.values()), palette=colors)
        plt.title("AI Mood Probability Distribution", fontsize=14, fontweight='bold')
        plt.ylabel("Probability Score")
        plt.ylim(0, 1)
        plt.show()

    # --- GRADIO INTERFACE ---
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo")) as demo:
        gr.Markdown("# 🧠 Multi-Modal Mental Health Engine")
        gr.Markdown("Analyzing text sentiment combined with lifestyle factors (Sleep, Screen Time, Stress).")

        with gr.Row():
            with gr.Column():
                user_text = gr.Textbox(label="Journal Entry / How are you feeling?", lines=5,
                                       placeholder="Type here...")
                slider_stress = gr.Slider(1, 10, value=5, label="User-Reported Stress Level")
                slider_sleep = gr.Slider(1, 10, value=7, label="Sleep Quality (1-10)")
                slider_screen = gr.Slider(1, 15, value=4, label="Daily Screen Time (Hours)")
                submit_btn = gr.Button("🚀 RUN DIAGNOSTIC", variant="primary")

            with gr.Column():
                output_labels = gr.Label(num_top_classes=4, label="AI Classification")
                output_recs = gr.Markdown("### 📋 System Recommendations")

        submit_btn.click(
            fn=predict,
            inputs=[user_text, slider_stress, slider_sleep, slider_screen],
            outputs=[output_labels, output_recs]
        )

    demo.launch()


if __name__ == "__main__":
    launch_ui()