import torch
import matplotlib.pyplot as plt
from data_trf import load_imdb,load_imdb_synth, load_xor
from Q1 import make_batches
import optuna

datasets = {
    "imdb": load_imdb,
    "imdb_synth": load_imdb_synth,
    "xor": load_xor,
}

def prepare_batches(x, y, batch_size, pad_idx):
    batches_x, batches_y = [], []

    for i in range(0, len(x), batch_size):
        batch_x = x[i:i + batch_size]
        batch_y = y[i:i + batch_size]

        # Limit sequence length to 256
        batch_x = [seq[:256] for seq in batch_x]

        batches_x.append(
            make_batches(
                batch_x,
                batch_y,
                sum(len(seq) for seq in batch_x),
                pad_idx
            )[0][0]
        )

        batches_y.append(torch.tensor(batch_y, dtype=torch.long))

    return batches_x, batches_y

def objective(trial, model_id, x_train, y_train, x_val, y_val, vocab_size, numcls, pad_idx):

    # Hyperparameters to optimize
    lr = trial.suggest_float("lr", 0.0001, 0.03, log=True)
    batch_size = trial.suggest_categorical(
        "batch_size", [4, 8, 16, 32, 64]
    )

    # Prepare batches
    batch_x, batch_y = prepare_batches(
        x_train, y_train, batch_size, pad_idx
    )

    batch_x_val, batch_y_val = prepare_batches(
        x_val, y_val, batch_size, pad_idx
    )
    seq_len = max(len(seq) for seq in x_train + x_val)

    # Create a new model for this trial
    model = model_id(
        vocab_size=vocab_size,
        numcls=numcls,
        #seq_len=seq_len,
        pad_idx=pad_idx,
        emb=300
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0

    for epoch in range(5): #maybe try less epochs for speed
        print(f"Epoch {epoch + 1}")

        train(batch_x, batch_y, model, optimizer)
        acc = evaluate(batch_x_val, batch_y_val, model)
        print(f"Validation accuracy: {acc}")

        best_acc = max(best_acc, acc)

        # Report progress to Optuna
        trial.report(acc, epoch)

        # Stop unpromising trials
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_acc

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

def optimizer_function(model_id, dataset_loaders=None):

    best_params = {}
    if dataset_loaders is None:
        dataset_loaders = datasets

    for name, loader in dataset_loaders.items():

        print(f"\nOptimizing hyperparameters for {name}")

        (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = loader()

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(),
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=10
            )
        )

        study.optimize(
            lambda trial: objective(
                trial,
                model_id,
                x_train,
                y_train,
                x_val,
                y_val,
                len(i2w),
                numcls,
                w2i[".pad"]
            ),
            n_trials=10
        )

        best_params[name] = study.best_params

        print(f"Best validation accuracy: {study.best_value}")
        print(f"Best hyperparameters: {study.best_params}")

    return best_params
