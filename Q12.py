import torch
import math
import torch.nn as nn
import torch.nn.functional as F

from Q11 import Transformer
from Q10 import create_batch
from data_trf import load_toy



(train, test), (i2c, c2i) = load_toy(final=False)

num_batches = 1000
L = 256
emb = 300
heads = 6
blocks = 6
batch_size = 32
lr = 0.0001 #0.001, 0.0003


model = Transformer(vocab_size=len(i2c), seq_len=L, blocks=blocks, emb=emb, head=heads)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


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

            loss = F.cross_entropy(logits, target)
            loss_bits = loss / math.log(2)
            total_loss += loss_bits.item()
        average_loss = total_loss / num_batches

    return average_loss


#Initial Model Evaluation
initial_loss = evaluate(test, model, batch_size, L, num_batches)
print("Initial validation loss:", initial_loss, "bits")

#Training Loop

model.train()
training_loss = 0.0
for i in range(num_batches):
    batch = create_batch(train, batch_size, L + 1).long()

    input = batch[:, :-1]
    target = batch[:, 1:]

    optimizer.zero_grad()
    output = model(input)

    loss = F.cross_entropy(output.transpose(1, 2), target)
    loss.backward()
    optimizer.step()
    loss_bits = loss / math.log(2)
    training_loss += loss_bits.item()

print("Training loss:", training_loss / num_batches, "bits")

#Final Model Evaluation
final_loss = evaluate(test, model, batch_size, L, num_batches)
print("Final validation loss:", final_loss, "bits")