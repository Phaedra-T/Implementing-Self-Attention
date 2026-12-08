from Q4 import SimpleSelfAttentionClassifier
import torch
from data_trf import load_imdb, load_imdb_synth, load_xor
from utils import optimizer_function, train, evaluate, plot_accuracy, prepare_batches

datasets = {
    "imdb": load_imdb,
    "imdb_synth": load_imdb_synth,
    "xor": load_xor,
}
#best_params = optimizer_function(SimpleSelfAttentionClassifier)

param_set = {
    "imdb": {
        "lr": 0.003,
        "batch_size": 16
    },
    "imdb_synth": {
       "lr": 0.006,
        "batch_size": 4
    },
    "xor": {
        "lr": 0.004,
        "batch_size": 16
    }
}

accuracy_history = {name: [] for name in datasets}

epochs = 100

for name, loader in datasets.items():

    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()

    print(f"Training on {name} data")

    params = param_set[name]

    model = SimpleSelfAttentionClassifier(vocab_size=len(i2w), numcls=numcls, pad_idx=w2i[".pad"], emb=300)

    batch_x, batch_y = prepare_batches(x_train, y_train, params["batch_size"], w2i[".pad"])
    batch_x_val, batch_y_val = prepare_batches( x_val, y_val, params["batch_size"], w2i[".pad"])

    optimizer = torch.optim.Adam(model.parameters(),lr=params["lr"])

    for epoch in range(epochs):

        print(f"Epoch {epoch + 1}")

        loss = train(batch_x, batch_y, model, optimizer)
        print(f"Training loss: {loss}")

        acc = evaluate(batch_x_val, batch_y_val, model)
        print(f"Accuracy: {acc}")

        accuracy_history[name].append(acc)

plot_accuracy(accuracy_history)