from q2 import BaselineClassifier
import torch
from data_trf import load_imdb, load_imdb_synth, load_xor
from q1 import make_batches

datasets = {
    "imdb": load_imdb,
    "imdb_synth": load_imdb_synth,
    "xor": load_xor,
}

param_set = {
    "pool": "mean",
    "epochs": 5
}

def train(x, y, model):

    running_loss= 0.0

    for i in range(len(x)):
        output = model(x[i])
        loss = torch.nn.functional.cross_entropy(output,y[i])

        loss.backward()

        running_loss += loss.item()
    epoch_loss = running_loss / len(x)

    return epoch_loss        


            
def evaluate(x, y, model):
    total_correct, total = 0, 0
    for i in range(len(x)):
        output = model(x[i])
        preds = output.argmax(dim=1)
        total_correct += (preds == y[i]).sum().item()
        total += len(y[i])

    total_acc = total_correct/total
    return total_acc




for name , loader in datasets.items():
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()
    print(f"Training on {name} data")


    model = BaselineClassifier(vocab_size=len(i2w), numcls=numcls, emb=300, pool=param_set["pool"])
    limit = max(len(s) for s in x_train + x_val)
    batch_x, batch_y = make_batches(x_train, y_train, limit, w2i[".pad"])
    
    for epoch in range(param_set["epochs"]):
        print(f"Epoch {epoch}")
        loss = train(batch_x, batch_y, model )
        print(f"Training loss: {loss}")
        acc = evaluate(model, x_val, y_val)
        print(f"Accuracy: {acc}")


