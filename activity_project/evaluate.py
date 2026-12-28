import json
from shutil import copyfile
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay
import config as c
from data import load_split

# Evaluate every saved model on the same official test set.
x_test, y_test = load_split("test")
rows = []
epochs = range(1, c.EPOCHS + 1)
for name in ["dense", "rnn", "gru", "lstm"]:
    model = tf.keras.models.load_model(f"models/{name}.keras")
    _, accuracy = model.evaluate(x_test, y_test)
    with open(f"results/{name}_history.json") as file:
        run = json.load(file)
    rows.append([name, model.count_params(), accuracy * 100, run["training_time"]])

    # Compare training and validation for both metrics.
    history = run["history"]
    _, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ["accuracy", "loss"]):
        axis.plot(epochs, history[metric], label="Training")
        axis.plot(epochs, history["val_" + metric], label="Validation")
        axis.set_title(name.upper() + " " + metric)
        axis.set_xlabel("Epoch")
        axis.legend()
    plt.tight_layout()
    plt.savefig(f"results/curves_{name}.png")
    plt.close()

# Save the comparison and copy the most accurate model.
columns = ["Model", "Parameters", "Test accuracy (%)", "Training time (s)"]
table = pd.DataFrame(rows, columns=columns)
print(table)
table.to_csv("results/comparison.csv", index=False)
best = table.loc[table["Test accuracy (%)"].idxmax(), "Model"]
copyfile(f"models/{best}.keras", "models/best_model.keras")
print("Best model:", best)

# Count true and predicted activities for the winner.
model = tf.keras.models.load_model("models/best_model.keras")
predicted = model.predict(x_test).argmax(axis=1)
_, axis = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(
    y_test, predicted, display_labels=c.CLASS_NAMES,
    xticks_rotation=45, cmap="Blues", ax=axis
)
plt.title(best.upper() + " test predictions")
plt.tight_layout()
plt.savefig("results/cm_best.png")
