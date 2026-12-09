from unittest import loader

import torch
import torch.nn as nn
import math

from data_trf import load_xor
from utils import optimizer_function, train, evaluate, plot_accuracy, prepare_batches
from Q4 import SimpleSelfAttentionClassifier

class MultiHeadAttention(nn.Module):

    def __init__(self, vocab_size, numcls, seq_len, pad_idx, emb=300, heads=6):
        super().__init__()

        self.pad_idx = pad_idx
        self.heads = heads

        self.query = nn.Linear(emb, emb)
        self.key = nn.Linear(emb, emb)
        self.value = nn.Linear(emb, emb)

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.pos_emb = nn.Embedding(num_embeddings = seq_len, embedding_dim = emb)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):

        padding_mask = x.eq(self.pad_idx)

        x = self.embedding(x)  

        positions = torch.arange(x.size(1), device=x.device)
        pos = self.pos_emb(positions)

        x = x + pos

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        hemb = q.size(-1) // self.heads

        q = q.reshape(q.size(0), q.size(1), hemb, self.heads).transpose(1,2)
        k = k.reshape(k.size(0), k.size(1), hemb, self.heads).transpose(1,2)
        v = v.reshape(v.size(0), v.size(1), hemb, self.heads).transpose(1,2)

        #self-attention
        w = q @ k.transpose(2,3)
        W = w.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        W = W / math.sqrt(hemb)
        W = torch.softmax(W, dim = -1)
        y = W @ v

        y = y.transpose(1, 2)
        y = y.reshape(y.size(0), y.size(1), -1)

        y = y.masked_fill(padding_mask.unsqueeze(-1),float("-inf"))

        #Select pooling
        y = y[:, 0, :]

        output = self.linear(y)

        return  output


class SimpleSelfAttentionClassifier_2(nn.Module):

    def __init__(self, vocab_size, numcls, pad_idx, emb=300, seq_len=None):
        super().__init__()

        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb, padding_idx=pad_idx,)
        self.pos_emb = nn.Embedding(num_embeddings = seq_len, embedding_dim = emb)
        self.linear = nn.Linear(emb, numcls)

    def forward(self, x):

        padding_mask = x.eq(self.pad_idx)
 
        x = self.embedding(x)  
        
        positions = torch.arange(x.size(1), device=x.device)
        pos = self.pos_emb(positions)
        
        x = x + pos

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


dataset = {
    "xor": load_xor,
}

models = {
    "SimpleSelfAttentionClassifier": SimpleSelfAttentionClassifier,
    "SimpleSelfAttentionClassifier_2": SimpleSelfAttentionClassifier_2,
}
accuracy_history = {model_name: [] for model_name in models}
epochs = 100

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_xor()
seq_len = max(len(seq) for seq in x_train + x_val)

for model_name, model_class in models.items():
    print(f"\nFinding best parameters for {model_name} on XOR data")

    best_params = optimizer_function(model_class, dataset)
    params = best_params["xor"]

    model = model_class(vocab_size=len(i2w),numcls=numcls,pad_idx=w2i[".pad"],seq_len=seq_len,)

    batch_x, batch_y = prepare_batches(x_train, y_train, params["batch_size"], w2i[".pad"])
    batch_x_val, batch_y_val = prepare_batches( x_val, y_val, params["batch_size"], w2i[".pad"])
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    print(f"Training {model_name} on XOR data")
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}")
        loss = train(batch_x, batch_y, model, optimizer)
        print(f"Training loss: {loss}")

        acc = evaluate(batch_x_val, batch_y_val, model)
        print(f"Accuracy: {acc}")
        accuracy_history[model_name].append(acc)

plot_accuracy(accuracy_history)
