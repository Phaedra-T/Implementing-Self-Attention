import torch
import torch.nn as nn
import math

class MultiHeadAttentionClassifier(nn.Module):

    def __init__(self, vocab_size, numcls, pad_idx, emb=300, heads=6):
        super().__init__()

        self.pad_idx = pad_idx
        self.heads = heads

        self.query = nn.Linear(emb, emb)
        self.key = nn.Linear(emb, emb)
        self.value = nn.Linear(emb, emb)

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):

        padding_mask = x.eq(self.pad_idx)

        x = self.embedding(x)  

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        hemb = q.size(-1) // self.heads

        q = q.reshape(q.size(0), q.size(1), hemb, self.heads).transpose(1, 2).transpose(1, 3)
        k = k.reshape(k.size(0), k.size(1), hemb, self.heads).transpose(1, 2).transpose(1, 3)
        v = v.reshape(v.size(0), v.size(1), hemb, self.heads).transpose(1, 2).transpose(1, 3)


        #self-attention
        w = q @ k.transpose(2,3)
        w = w / math.sqrt(hemb)
        W = w.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        W = torch.softmax(W, dim = -1)
        y = W @ v

        y = y.transpose(1, 2)
        y = y.reshape(y.size(0), y.size(1), -1)

        #y = y.masked_fill(padding_mask.unsqueeze(-1),float("-inf"))

        #Select pooling
        y = y[:, 0, :]

        output = self.linear(y)

        return  output




