import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):

    def __init__(self, emb=300, heads=6):
        super().__init__()

        self.heads = heads

        self.query = nn.Linear(emb, emb)
        self.key = nn.Linear(emb, emb)
        self.value = nn.Linear(emb, emb)

    def forward(self, x):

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

        #causal masking
        i, j = torch.triu_indices(w.shape[-2], w.shape[-1], offset=1,  device=w.device) # elements above the diagonal
        w[..., i, j] = float("-inf")
        W = torch.softmax(w, dim = -1)
        y = W @ v

        y = y.transpose(1, 2)
        y = y.reshape(y.size(0), y.size(1), -1)


        return  y

class Block(nn.Module):

    def __init__(self, emb=300, heads = 6):
        super().__init__()

        self.attention = MultiHeadAttention(emb, heads)
        self.layernorm1 = nn.LayerNorm(emb)
        self.layernorm2 = nn.LayerNorm(emb)
        self.ff = nn.Sequential(
            nn.Linear(emb, 4 * emb),
            nn.ReLU(),
            nn.Linear(4 * emb, emb)
        )
        self.dropout = nn.Dropout(0.1)
        


    def forward(self, x):
        y = self.layernorm1(x)
        y = self.attention(y)
        y = self.dropout(y)
        x = x + y

        y = self.layernorm2(x)
        y = self.ff(y)
        y = self.dropout(y)

        output = x + y
        return output

class Transformer(nn.Module):

    def __init__(self, vocab_size, seq_len, pad_idx, emb=300, head = 6):
        super().__init__()

        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.pos_emb = nn.Embedding(num_embeddings = seq_len, embedding_dim = emb)

        self.transformer_blocks = nn.ModuleList([
                Block(emb, head),
                Block(emb, head),
                Block(emb, head)
            ])
        self.linear = nn.Linear(emb, vocab_size)

    def forward(self, x):
        
        x = self.embedding(x)  
        
        positions = torch.arange(x.size(1), device=x.device)
        pos = self.pos_emb(positions)
        
        x = x + pos
        for block in self.transformer_blocks:
            x = block(x)

        output = self.linear(x)

        return output
