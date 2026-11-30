import torch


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
