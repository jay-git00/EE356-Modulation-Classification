import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import config

def plot_accuracy_vs_snr(all_results):
    """Plots Accuracy vs SNR for multiple models."""
    plt.figure(figsize=(10, 7))
    
    markers = ['o', 's', '^']
    for idx, (model_name, results) in enumerate(all_results.items()):
        if results is None: continue
        snrs = sorted([int(k) for k in results['snr_acc'].keys()])
        accs = [results['snr_acc'][snr]*100 for snr in snrs]
        plt.plot(snrs, accs, marker=markers[idx%len(markers)], linewidth=2, label=model_name)
        
    plt.axhline(y=100/12, color='r', linestyle='--', alpha=0.5, label='Random Guessing')
    
    plt.title('Modulation Classification Accuracy vs SNR', fontsize=16)
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=14)
    plt.ylabel('Accuracy (%)', fontsize=14)
    plt.xticks(config.SNR_RANGE)
    plt.yticks(np.arange(0, 105, 10))
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'accuracy_vs_snr.png')
    plt.savefig(save_path, dpi=300)
    print(f"Saved {save_path}")

def plot_confusion_matrix(cm, model_name):
    """Plots a confusion matrix heatmap."""
    plt.figure(figsize=(12, 10))
    
    # Normalize by row
    cm_norm = np.array(cm).astype('float') / np.array(cm).sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=config.MODULATIONS, yticklabels=config.MODULATIONS)
                
    plt.title(f'Normalized Confusion Matrix - {model_name}', fontsize=16)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, f'confusion_matrix_{model_name}.png')
    plt.savefig(save_path, dpi=300)
    print(f"Saved {save_path}")

def plot_training_curves(models):
    """Plots training and validation loss/accuracy."""
    plt.figure(figsize=(15, 6))
    
    for idx, model_name in enumerate(models):
        hist_path = os.path.join(config.RESULTS_DIR, f"{model_name}_history.json")
        if not os.path.exists(hist_path): continue
            
        with open(hist_path, 'r') as f:
            hist = json.load(f)
            
        epochs = range(1, len(hist['train_acc']) + 1)
        
        plt.subplot(1, 2, 1)
        plt.plot(epochs, hist['train_loss'], label=f'{model_name} Train')
        plt.plot(epochs, hist['val_loss'], '--', label=f'{model_name} Val')
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, [x*100 for x in hist['train_acc']], label=f'{model_name} Train')
        plt.plot(epochs, [x*100 for x in hist['val_acc']], '--', label=f'{model_name} Val')
        
    plt.subplot(1, 2, 1)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.title('Training and Validation Accuracy', fontsize=14)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, 'training_curves.png')
    plt.savefig(save_path, dpi=300)
    print(f"Saved {save_path}")
