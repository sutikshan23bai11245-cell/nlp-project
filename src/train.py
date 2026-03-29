import torch  # Fixed: Added missing import
import pandas as pd
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset


def run_training():
    # 1. Setup Device (Mac GPU)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"--- Training on: {device} ---")

    # 2. Load the cleaned data
    processed_path = "data/processed/cleaned_data.csv"
    if not os.path.exists(processed_path):
        print("Error: Cleaned data not found!")
        return

    df = pd.read_csv(processed_path).dropna()

    # 3. Handle the 'status' column (since your CSV uses 'status' instead of 'label')
    print("--- Mapping 'status' to numerical categories ---")
    df['label'] = df['status'].astype('category').cat.codes
    num_labels = df['label'].nunique()

    # Create Dataset using your 'cleaned_text' and the new numeric 'label'
    dataset = Dataset.from_pandas(df[['cleaned_text', 'label']])
    dataset = dataset.rename_column("cleaned_text", "text")

    # 4. Tokenization
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_func(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    print("--- Tokenizing data... ---")
    tokenized_datasets = dataset.map(tokenize_func, batched=True)

    # 5. Load Model
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(device)

    # 6. Define Training Settings
    # 6. Define Training Settings
    training_args = TrainingArguments(
        output_dir="./models/results",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        # logging_dir is replaced by this:
        logging_strategy="steps",
        logging_steps=10,
        report_to="none"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
    )
    # 7. Start Training
    print("--- Starting Training (GPU check: mps) ---")
    trainer.train()

    # 8. Save
    os.makedirs("models/final_model", exist_ok=True)
    model.save_pretrained("./models/final_model")
    tokenizer.save_pretrained("./models/final_model")
    print("--- Success! Model saved to ./models/final_model ---")


if __name__ == "__main__":
    run_training()