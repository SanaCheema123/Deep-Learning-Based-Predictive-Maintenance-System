"""Small sequence-to-one LSTM regressor for C-MAPSS RUL."""
import torch
from torch import nn


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int = 18, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        if min(input_size, hidden_size, num_layers) < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid LSTM dimensions or dropout")
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.lstm.input_size:
            raise ValueError(f"Expected (batch, time, {self.lstm.input_size}) input")
        output, _ = self.lstm(x)
        return self.head(output[:, -1]).squeeze(-1)
