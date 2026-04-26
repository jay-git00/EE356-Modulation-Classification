import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.generate_hybrid_dataset import generate_dataset
from src.dataset import get_dataloaders
from src.train import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_accuracy_vs_snr, plot_confusion_matrix, plot_training_curves
import src.config as config

def main():
    print("="*50)
    print("EE356 Modulation Classification Pipeline")
    print("="*50)
    
    # 1. Generate Dataset
    if not os.path.exists(config.DATASET_PATH):
        print("\n[Step 1] Generating Hybrid Dataset...")
        generate_dataset()
    else:
        print(f"\n[Step 1] Dataset already exists at {config.DATASET_PATH}. Skipping generation.")
        
    # 2. Get DataLoaders
    print("\n[Step 2] Loading data into PyTorch...")
    train_loader, val_loader, test_loader, _ = get_dataloaders()
    
    # 3. Train Models
    models_to_run = ['BaselineCNN', 'CNN_LSTM']
    
    print("\n[Step 3] Training Models...")
    for model_name in models_to_run:
        weights_path = os.path.join(config.RESULTS_DIR, f"{model_name}_best.pth")
        if not os.path.exists(weights_path):
            print(f"--- Training {model_name} ---")
            train_model(model_name, train_loader, val_loader)
        else:
            print(f"--- Model {model_name} already trained. Skipping. ---")
            
    # 4. Evaluate Models
    print("\n[Step 4] Evaluating Models on Test Set...")
    all_results = {}
    for model_name in models_to_run:
        print(f"--- Evaluating {model_name} ---")
        results = evaluate_model(model_name, test_loader)
        all_results[model_name] = results
        
        if results is not None:
            # Plot individual confusion matrix
            plot_confusion_matrix(results['confusion_matrix'], model_name)
            
    # 5. Generate Overall Plots
    print("\n[Step 5] Generating Comparison Plots...")
    plot_accuracy_vs_snr(all_results)
    plot_training_curves(models_to_run)
    
    print("\nPipeline Complete! Check the 'results' folder for your plots.")

if __name__ == "__main__":
    main()
