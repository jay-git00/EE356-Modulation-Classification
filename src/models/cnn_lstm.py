import torch
import torch.nn as nn

class CNN_LSTM(nn.Module):
    def __init__(self, num_classes=12):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 64, kernel_size=7, padding=3)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)
        
        # LSTM takes input of shape (batch, seq_len, input_size)
        # Our CNN output is (batch, channels, seq_len)
        self.lstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(
            nn.Linear(256, 128),  # 128 * 2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x: (batch, 2, 1024)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        
        # Reshape for LSTM: (batch, seq_len, channels)
        x = x.transpose(1, 2)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Take the output of the last time step
        # Since it's bidirectional, we concatenate the last hidden states of both directions
        out = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        
        return self.fc(out)
