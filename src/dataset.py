import torch
from torch.utils.data import Dataset, DataLoader, random_split
import config

class ModulationDataset(Dataset):
    def __init__(self, data, labels, snrs):
        self.data = data
        self.labels = labels
        self.snrs = snrs
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx], self.snrs[idx]

def get_dataloaders(batch_size=config.BATCH_SIZE):
    dataset_dict = torch.load(config.DATASET_PATH, weights_only=True)
    
    train_data = dataset_dict['train_data']
    train_labels = dataset_dict['train_labels']
    train_snrs = dataset_dict['train_snrs']
    
    test_data = dataset_dict['test_data']
    test_labels = dataset_dict['test_labels']
    test_snrs = dataset_dict['test_snrs']
    
    full_train_dataset = ModulationDataset(train_data, train_labels, train_snrs)
    test_dataset = ModulationDataset(test_data, test_labels, test_snrs)
    
    # Split the train_files data into train and validation sets
    total_train_size = len(full_train_dataset)
    val_size = int(0.15 * total_train_size)
    train_size = total_train_size - val_size
    
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader, test_dataset
