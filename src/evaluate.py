import os
import torch
import numpy as np
from sklearn.metrics import confusion_matrix
import config
from dataset import get_dataloaders
from models import ResNet1D, CNN_LSTM, BaselineCNN

def evaluate_model(model_name, test_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_name == 'ResNet1D':
        model = ResNet1D(num_classes=len(config.MODULATIONS))
    elif model_name == 'CNN_LSTM':
        model = CNN_LSTM(num_classes=len(config.MODULATIONS))
    else:
        model = BaselineCNN(num_classes=len(config.MODULATIONS))
        
    weights_path = os.path.join(config.RESULTS_DIR, f"{model_name}_best.pth")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    else:
        print(f"Warning: No weights found for {model_name} at {weights_path}")
        return None, None
        
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_snrs = []
    
    with torch.no_grad():
        for data, labels, snrs in test_loader:
            data = data.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_snrs.extend(snrs.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)
    
    # Calculate accuracy vs SNR
    snr_acc = {}
    for snr in config.SNR_RANGE:
        idx = (all_snrs == snr)
        if np.sum(idx) > 0:
            acc = np.mean(all_preds[idx] == all_labels[idx])
            snr_acc[snr] = float(acc)
            
    # Calculate overall confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(config.MODULATIONS)))
    
    results = {
        'snr_acc': snr_acc,
        'confusion_matrix': cm.tolist()
    }
    
    return results

if __name__ == "__main__":
    _, _, test_loader, _ = get_dataloaders()
    res = evaluate_model('BaselineCNN', test_loader)
    print(res)
