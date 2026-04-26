import os
import json
import matplotlib.pyplot as plt
import numpy as np
import torch
import config
from dataset import get_dataloaders
from evaluate import evaluate_model

def plot_combined_snr():
    print("Evaluating models to get SNR accuracy...")
    _, _, test_loader, _ = get_dataloaders()
    
    models = ['BaselineCNN', 'ResNet1D', 'CNN_LSTM']
    colors = ['#60A5FA', '#A78BFA', '#34D399'] # Blue, Purple, Green
    
    plt.figure(figsize=(10, 6), facecolor='#1A1A1A')
    ax = plt.gca()
    ax.set_facecolor('#1A1A1A')
    
    for i, model_name in enumerate(models):
        res = evaluate_model(model_name, test_loader)
        if res:
            snr_acc = res['snr_acc']
            snrs = sorted(list(snr_acc.keys()))
            accs = [snr_acc[s] * 100 for s in snrs]
            plt.plot(snrs, accs, marker='o', linewidth=2.5, markersize=8, 
                     color=colors[i], label=model_name)
    
    plt.title('Accuracy vs SNR (All Models)', color='white', fontsize=16, pad=20)
    plt.xlabel('Signal-to-Noise Ratio (dB)', color='white', fontsize=14)
    plt.ylabel('Classification Accuracy (%)', color='white', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.3, color='#888888')
    plt.legend(facecolor='#2A2A2A', edgecolor='#555555', labelcolor='white', fontsize=12)
    plt.tick_params(colors='white', labelsize=12)
    
    # Stylize spines
    for spine in ax.spines.values():
        spine.set_color('#555555')
        
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'accuracy_vs_snr_combined.png'), 
                facecolor='#1A1A1A', edgecolor='none')
    plt.close()
    print("Saved accuracy_vs_snr_combined.png")

def plot_combined_training():
    print("Loading training histories...")
    models = ['BaselineCNN', 'ResNet1D', 'CNN_LSTM']
    colors = ['#60A5FA', '#A78BFA', '#34D399'] # Blue, Purple, Green
    
    plt.figure(figsize=(10, 6), facecolor='#1A1A1A')
    ax = plt.gca()
    ax.set_facecolor('#1A1A1A')
    
    for i, model_name in enumerate(models):
        hist_path = os.path.join(config.RESULTS_DIR, f"{model_name}_history.json")
        if os.path.exists(hist_path):
            with open(hist_path, 'r') as f:
                hist = json.load(f)
            val_acc = [acc * 100 for acc in hist['val_acc']]
            epochs = range(1, len(val_acc) + 1)
            plt.plot(epochs, val_acc, linewidth=2.5, color=colors[i], label=model_name)
    
    plt.title('Validation Accuracy over Epochs', color='white', fontsize=16, pad=20)
    plt.xlabel('Epoch', color='white', fontsize=14)
    plt.ylabel('Validation Accuracy (%)', color='white', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.3, color='#888888')
    plt.legend(facecolor='#2A2A2A', edgecolor='#555555', labelcolor='white', fontsize=12)
    plt.tick_params(colors='white', labelsize=12)
    
    for spine in ax.spines.values():
        spine.set_color('#555555')
        
    plt.tight_layout()
    plt.savefig(os.path.join(config.RESULTS_DIR, 'training_curves_combined.png'), 
                facecolor='#1A1A1A', edgecolor='none')
    plt.close()
    print("Saved training_curves_combined.png")

if __name__ == '__main__':
    plot_combined_training()
    plot_combined_snr()
