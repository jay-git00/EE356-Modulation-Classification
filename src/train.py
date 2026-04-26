import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import json
import config
from dataset import get_dataloaders
from models import ResNet1D, CNN_LSTM, BaselineCNN

def train_model(model_name, train_loader, val_loader, epochs=config.EPOCHS):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training {model_name} on {device}")
    
    if model_name == 'ResNet1D':
        model = ResNet1D(num_classes=len(config.MODULATIONS))
    elif model_name == 'CNN_LSTM':
        model = CNN_LSTM(num_classes=len(config.MODULATIONS))
    else:
        model = BaselineCNN(num_classes=len(config.MODULATIONS))
        
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        # Training Phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for data, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            data, labels = data.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * data.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        scheduler.step()
        
        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for data, labels, _ in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                data, labels = data.to(device), labels.to(device)
                outputs = model(data)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * data.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        # Calculate epoch metrics
        t_loss = train_loss / train_total
        t_acc = train_correct / train_total
        v_loss = val_loss / val_total
        v_acc = val_correct / val_total
        
        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)
        
        print(f"Epoch {epoch+1} | Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f}")
        
        # Save best model
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            save_path = os.path.join(config.RESULTS_DIR, f"{model_name}_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> Saved new best model to {save_path}")
            
    # Save training history
    with open(os.path.join(config.RESULTS_DIR, f"{model_name}_history.json"), 'w') as f:
        json.dump(history, f)
        
    return model

if __name__ == "__main__":
    train_loader, val_loader, _, _ = get_dataloaders()
    train_model('BaselineCNN', train_loader, val_loader, epochs=5) # fast test
