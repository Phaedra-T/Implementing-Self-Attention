import torch
import math
import torch.distributions as dist
import torch.nn.functional as F
import matplotlib.pyplot as plt

from data_trf import load_toy
from Q10 import create_batch
from Q11 import Transformer


def sample(lnprobs, temperature=1.0):
    """
    Sample an element from a categorical distribution
    :param lnprobs: Outcome logits
    :param temperature: Sampling temperature. 1.0 follows the given
    distribution, 0.0 returns the maximum probability element.
    :return: The index of the sampled element.
    """
    if temperature == 0.0:
        return lnprobs.argmax()

    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample()

def generate(model, seed, steps):
    model.eval()
    with torch.no_grad():
        for i in range(steps):
            output = model(seed)
            logits = output [0, -1, :] #probability of the next character

            y = sample(logits)
            seed = torch.cat((seed, y.reshape(1, 1)), dim=1)
    return ''.join(i2c[idx] for idx in seed[0].tolist())

def create_plots(training_losses, gradient_norms):
    #Loss plot
    plt.figure(figsize=(10, 5))
    plt.plot(training_losses)
    plt.xlabel("Training batch")
    plt.ylabel("Training loss (bits)")
    plt.title("Training Loss")
    plt.grid()
    plt.show()

    #Gradient plot
    plt.figure(figsize=(10, 5))
    plt.plot(gradient_norms)
    plt.xlabel("Training batch")
    plt.ylabel("Gradient norm")
    plt.title("Gradient Norm")
    plt.grid()
    plt.show()

def evaluate(test, model, batch_size, L, num_batches):
    total_loss = 0

    model.eval()

    with torch.no_grad():
        for i in range(num_batches):
            batch = create_batch(test, batch_size, L + 1).long()
            input = batch[:,:-1]
            target = batch[:,-1]

            output = model(input)
            logits = output[:, -1, :]

            loss = F.cross_entropy(logits, target, reduction='sum')
            loss = loss / target.numel()
            loss_bits = loss / math.log(2)
            total_loss += loss_bits.item()
        average_loss = total_loss / num_batches

    return average_loss

S = 16
L = 256
lr = 0.001
emb = 300
heads = 6
blocks = 6
batch_size = 32
steps = 10000
n_chars = 100       # Number of characters generated per sample
num_batches = 50000
warmup_steps = 1000

(train, test), (i2c, c2i) = load_toy(final=False)

seed = create_batch(test,1, S).long()

model = Transformer(vocab_size=len(i2c), seq_len=L, blocks=blocks, emb=emb, head=heads)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

#Training Loop
training_losses = []
training_loss = 0.0
gradient_norms = []
for i in range(num_batches):

    current_lr = lr * min((i + 1) / warmup_steps, 1.0)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr

    model.train()
    batch = create_batch(train, batch_size, L + 1).long()

    input = batch[:, :-1]
    target = batch[:, 1:]

    optimizer.zero_grad()
    output = model(input)

    loss = F.cross_entropy(output.transpose(1, 2), target,reduction='sum')
    loss = loss / target.numel()
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    gradient_norms.append(grad_norm.item())

    optimizer.step()

    loss_bits = loss / math.log(2)
    training_losses.append(loss_bits.item())
    training_loss += loss_bits.item()

    if (i+1) % steps == 0:
        val_loss = evaluate(test, model, batch_size, L, 1000 ) #steps
        print(f"Batch {i+1}: Validation loss {val_loss:.4f} bits")

        sample_text = generate(model, seed.clone(), n_chars)
        print("Generated text:", sample_text)

print("Training loss:", training_loss / num_batches, "bits")
create_plots(training_losses, gradient_norms)
