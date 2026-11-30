import torch
from data_trf import load_imdb

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)


def pad_batch(batch, pad_idx):
    l_max = max(len(seq) for seq in batch)
    padded_batch = []
    for seq in batch:
        padded_seq = seq + [pad_idx] * (l_max - len(seq))
        padded_batch.append(padded_seq)
    return torch.tensor(padded_batch, dtype=torch.long)


def make_batches(x, y, limit, pad_idx):
    batches_x, batches_y = [], []
    batch_x, batch_y = [], []
    curr_limit = 0

    for i in range(len(x)):
        if curr_limit + len(x[i]) <= limit:
            batch_x.append(x[i])
            batch_y.append(y[i])
            curr_limit += len(x[i])
        else:
            batches_x.append(pad_batch(batch_x, pad_idx))
            batches_y.append(torch.tensor(batch_y, dtype=torch.long))
            batch_x, batch_y = [x[i]], [y[i]]
            curr_limit = len(x[i])
        if i == len(x) - 1:
            batches_x.append(pad_batch(batch_x, pad_idx))
            batches_y.append(torch.tensor(batch_y, dtype=torch.long))

    return batches_x, batches_y


limit = max(len(seq) for seq in x_train)
batched_x_train, batched_y_train = make_batches(x_train, y_train, limit, w2i[".pad"])

print(len(batched_x_train), len(batched_y_train))
print(batched_x_train[0].shape, batched_y_train[0].shape)
print(batched_x_train[-1].shape, batched_y_train[-1].shape)
print(batched_x_train[0][-3:])
