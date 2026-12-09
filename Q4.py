import torch
import torch.nn as nn

class SimpleSelfAttentionClassifier(nn.Module):

    def __init__(self, vocab_size, numcls, pad_idx, emb=300, seq_len=None):
        super().__init__()

        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):

        padding_mask = x.eq(self.pad_idx)

        x = self.embedding(x)  

        #simple self-attention
        w = x @ x.transpose(-2, -1)
        W = w.masked_fill(padding_mask.unsqueeze(1), float("-inf"))
        W = torch.softmax(W, dim = -1)
        y = W @ x

        #max pooling
        y = y.masked_fill(padding_mask.unsqueeze(-1),float("-inf"))

        # Max pooling
        #y = y.max(dim=1).values

        #Select pooling
        y = y[:, 0, :]

        output = self.linear(y)

        return  output




