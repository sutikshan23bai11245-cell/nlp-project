import os
from src.preprocess import run_cleaning
from src.train import run_training

def main():
    raw_folder = "data/raw"
    csv_files = [f for f in os.listdir(raw_folder) if f.endswith('.csv')]

    if not csv_files:
        print(f"Error: No CSV file found in {raw_folder}")
        return

    raw_data_path = os.path.join(raw_folder, csv_files[0])

    # Step 1: Preprocess
    run_cleaning(raw_data_path)

    # Step 2: Train
    run_training()


if __name__ == "__main__":
    main()