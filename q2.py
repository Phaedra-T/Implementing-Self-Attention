import torch
import torch.nn as nn


class BaselineClassifier(nn.Module):

    def __init__(self, vocab_size, numcls, emb=300, pool="mean"):
        super().__init__()

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb)
        self.pool = pool
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):
        x = self.embedding(x)  # (batch, time, emb)

        if self.pool == "mean":
            x = x.mean(dim=1)
        elif self.pool == "max":
            x = x.max(dim=1).values
        else:  # select
            x = x[:, 0, :]
        # x: (batch, emb)

        return self.linear(x)  # (batch, numcls) logits, no softmax

