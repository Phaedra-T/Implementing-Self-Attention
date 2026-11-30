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


if __name__ == "__main__":
    from data_trf import load_imdb

    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

    # vocab size = number of distinct tokens = len(i2w)
    model = BaselineClassifier(vocab_size=len(i2w), numcls=numcls, emb=300)

    batch = torch.randint(0, len(i2w), (4, 17), dtype=torch.long)
    for pool in ("mean", "max", "select"):
        model.pool = pool
        out = model(batch)
        print(pool, out.shape, out.dtype)
