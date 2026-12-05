from Q2 import BaselineClassifier
import torch
import matplotlib.pyplot as plt
from data_trf import load_imdb, load_imdb_synth, load_xor
from Q1 import make_batches

datasets = {
    "imdb": load_imdb,
    "imdb_synth": load_imdb_synth,
    "xor": load_xor,
}

param_set = {
    "pool": "mean",
    "epochs": 5,
    "optimizer": torch.optim.Adam,
    "lr": 0.01
}

def train(x, y, model, optimizer):
    model.train()

    running_loss= 0.0

    for i in range(len(x)):
        optimizer.zero_grad()
        output = model(x[i])
        loss = torch.nn.functional.cross_entropy(output,y[i])

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    epoch_loss = running_loss / len(x)

    return epoch_loss        


            
def evaluate(x, y, model):
    model.eval()
    total_correct, total = 0, 0
    
    with torch.no_grad():
        for i in range(len(x)):
            output = model(x[i])
            preds = output.argmax(dim=1)
            total_correct += (preds == y[i]).sum().item()
            total += len(y[i])

    total_acc = total_correct/total
    return total_acc


def plot_accuracy(accuracy_history):
    for name, accuracies in accuracy_history.items():
        epochs = range(1, len(accuracies) + 1)
        plt.plot(epochs, accuracies, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("Validation accuracy by dataset")
    plt.legend()
    plt.tight_layout()
    plt.show()


accuracy_history = {name: [] for name in datasets}

for name , loader in datasets.items():
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()
    print(f"Training on {name} data")

    model = BaselineClassifier(vocab_size=len(i2w), numcls=numcls, emb=300, pool=param_set["pool"])
    limit = max(len(s) for s in x_train + x_val)
    batch_x, batch_y = make_batches(x_train, y_train, limit, w2i[".pad"])
    batch_x_val, batch_y_val = make_batches(x_val, y_val, limit, w2i[".pad"])

    optimizer = param_set["optimizer"](model.parameters(), lr=param_set["lr"])
    
    for epoch in range(param_set["epochs"]):
        print(f"Epoch {epoch}")

        loss = train(batch_x, batch_y, model, optimizer)
        print(f"Training loss: {loss}")

        acc = evaluate(batch_x_val, batch_y_val, model)
        print(f"Accuracy: {acc}")
        accuracy_history[name].append(acc)

plot_accuracy(accuracy_history)

