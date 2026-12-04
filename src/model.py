import torch
import torch.nn as nn

class KneeAngleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_dim_1=64, hidden_dim_2=32, fc_units=16, output_size=1, dropout=0.2):
        super(KneeAngleLSTM, self).__init__()
        
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        
        # 1st LSTM layer: Input size = 1 (angle), 64 units
        self.lstm1 = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_dim_1, 
            num_layers=1, 
            batch_first=True
        )
        
        # Dropout layer (0.2)
        self.dropout = nn.Dropout(dropout)
        
        # 2nd LSTM layer: 32 units
        self.lstm2 = nn.LSTM(
            input_size=hidden_dim_1, 
            hidden_size=hidden_dim_2, 
            num_layers=1, 
            batch_first=True
        )
        
        # Fully connected layer (16 neurons)
        self.fc1 = nn.Linear(hidden_dim_2, fc_units)
        
        # ReLU Activation
        self.relu = nn.ReLU()
        
        # Output layer (1 neuron)
        self.fc2 = nn.Linear(fc_units, output_size)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length=20, input_size=1)
        
        # Pass through first LSTM
        out1, _ = self.lstm1(x)
        out1 = self.dropout(out1)
        
        # Pass through second LSTM
        out2, _ = self.lstm2(out1)
        
        # Extract last time step output!
        # out2 shape: (batch_size, seq_length=20, hidden_dim_2=32)
        # We index [:, -1, :] to get the final temporal feature
        last_time_step_out = out2[:, -1, :] 
        
        # Pass through fully connected layer with ReLU
        out = self.fc1(last_time_step_out)
        out = self.relu(out)
        
        # Final output layer prediction
        prediction = self.fc2(out)
        
        return prediction
