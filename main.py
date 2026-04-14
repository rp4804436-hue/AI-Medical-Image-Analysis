import os
from src.data_loader import get_data_generators
from src.model_builder import build_medical_model
from src.evaluator import save_plots

# Configurations
DATA_PATH = "data/train" # Ensure you have 'Normal' and 'Pneumonia' subfolders here
EPOCHS = 5

def run_pipeline():
    # 1. Check if data exists
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data folder not found at {DATA_PATH}")
        return

    # 2. Load Data
    print("--- Loading Datasets ---")
    train_gen, val_gen = get_data_generators(DATA_PATH)

    # 3. Build Model
    print("--- Initializing AI Model ---")
    model = build_medical_model()

    # 4. Train
    print("--- Starting Training (Simulation) ---")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS
    )

    # 5. Save & Evaluate
    if not os.path.exists('models'): os.makedirs('models')
    if not os.path.exists('outputs'): os.makedirs('outputs')
    
    model.save('models/pneumonia_model.h5')
    save_plots(history)
    print("--- Project Execution Complete ---")

if __name__ == "__main__":
    run_pipeline()