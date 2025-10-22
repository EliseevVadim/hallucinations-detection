import torch
import torch.nn as nn


class RNNForHallucinationDetection(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, rnn_units: int, dropout_rate: float,
                 recurrent_dropout_rate: float, max_sequence_length: int, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=rnn_units,
            batch_first=True,
            bidirectional=True,
            dropout=recurrent_dropout_rate
        )

        self.fc = nn.Linear(2 * rnn_units, 1)
        self.sigmoid = nn.Sigmoid()
        self.max_sequence_length = max_sequence_length

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        x = self.embedding(X)
        x = self.dropout(x)
        output, _ = self.rnn(x)
        print(output.shape)
        print(output[1])
        if output.size(1) < self.max_sequence_length:
            pad_len = self.max_sequence_length - output.size(1)
            pad = torch.zeros(output.size(0), pad_len, output.size(2), device=output.device)
            output = torch.cat([output, pad], dim=1)
        elif output.size(1) > self.max_sequence_length:
            output = output[:, :self.max_sequence_length, :]

        last_output = output[:, -1, :]
        print(last_output.shape)
        print(last_output[1])
        logits = self.fc(last_output)
        return self.sigmoid(logits)
