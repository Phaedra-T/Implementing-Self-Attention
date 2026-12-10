import torch
import torch.nn as nn
import math

from utils import optimizer_function, train, evaluate, plot_accuracy, prepare_batches
from data_trf import load_imdb

class MultiHeadAttention(nn.Module):

    def __init__(self, emb=300, heads=6):
        super().__init__()

        self.heads = heads

        self.query = nn.Linear(emb, emb)
        self.key = nn.Linear(emb, emb)
        self.value = nn.Linear(emb, emb)

    def forward(self, x, padding_mask):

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
        


    def forward(self, x, padding_mask):
        y = self.layernorm1(x)
        y = self.attention(y, padding_mask)
        y = self.dropout(y)
        x = x + y

        y = self.layernorm2(x)
        y = self.ff(y)
        y = self.dropout(y)

        output = x + y
        return output

class Transformer(nn.Module):

    def __init__(self, vocab_size, numcls, seq_len, pad_idx, emb=300, head = 6):
        super().__init__()

        self.vocab_size = vocab_size
        self.numclas = numcls
        self.seq_len = seq_len
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.pos_emb = nn.Embedding(num_embeddings = seq_len, embedding_dim = emb)

        self.transformer_blocks = nn.ModuleList([
                Block(emb, head),
                Block(emb, head),
                Block(emb, head)
            ])
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):
        padding_mask = x.eq(self.pad_idx)
        
        x = self.embedding(x)  
        
        positions = torch.arange(x.size(1), device=x.device)
        pos = self.pos_emb(positions)
        
        x = x + pos
        for block in self.transformer_blocks:
            x = block(x, padding_mask)

        #Select pooling
        y = x[:, 0, :]

        output = self.linear(y)

        return output

dataset = {
    "imdb": load_imdb,
}

best_params = optimizer_function(Transformer, dataset)

param_set = {
    "imdb": {
        **best_params["imdb"]
    }
}

accuracy_history = {"imdb": []}
epochs = 100

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb()
seq_len = max(len(seq) for seq in x_train + x_val)

params = param_set["imdb"]

model = Transformer(len(i2w),numcls, seq_len, pad_idx=w2i[".pad"], emb=300, head=6)

batch_x, batch_y = prepare_batches(x_train, y_train, params["batch_size"], w2i[".pad"])
batch_x_val, batch_y_val = prepare_batches( x_val, y_val, params["batch_size"], w2i[".pad"])
optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
print("Longest batch:", max(batch.shape[1] for batch in batch_x))
print("Shortest batch:", min(batch.shape[1] for batch in batch_x))
print(f"Training on IMDB data")
for epoch in range(epochs):
    print(f"Epoch {epoch + 1}")
    loss = train(batch_x, batch_y, model, optimizer)
    print(f"Training loss: {loss}")

    acc = evaluate(batch_x_val, batch_y_val, model)
    print(f"Accuracy: {acc}")
    accuracy_history["imdb"].append(acc)

plot_accuracy(accuracy_history)
