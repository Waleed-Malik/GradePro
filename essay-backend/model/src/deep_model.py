import torch
import torch.nn as nn

class EssayBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # NOTE: training was done with *unidirectional* LSTM
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=False,  # IMPORTANT: must be False to match checkpoint
        )

        # Because bidirectional=False → output dim = hidden_dim
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len)
        """
        embedded = self.embedding(x)          # (batch, seq_len, embed_dim)
        lstm_out, _ = self.lstm(embedded)     # (batch, seq_len, hidden_dim)
        last = lstm_out[:, -1, :]             # (batch, hidden_dim)
        out = self.fc(last)                   # (batch, 1)
        return out.squeeze(1)                 # (batch,)
