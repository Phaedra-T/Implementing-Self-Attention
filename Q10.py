import torch


def create_batch(x, b, l):
    idx =  torch.randint(0, len(x)-l+1, (b,), device=x.device)
    idx = idx.reshape(b, 1) + torch.arange(l, device=x.device).reshape(1, l)
    batch = x[idx]
    return batch