import json
import time
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
import config as c
from data import get_data

tf.keras.utils.set_random_seed(c.SEED)
x, y, x_val, y_val, _, _ = get_data()

name = "dense"
model = tf.keras.Sequential([
    layers.Input(shape=(c.TIMESTEPS, c.CHANNELS)),
    layers.Flatten(),
    layers.Dense(c.UNITS, activation="relu"),
    layers.Dense(c.NUM_CLASSES, activation="softmax")
])
model.summary()

# Use Adam and a loss for integer labels.
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=c.LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Time training including validation.
start = time.perf_counter()
history = model.fit(
    x, y, validation_data=(x_val, y_val),
    epochs=c.EPOCHS, batch_size=c.BATCH_SIZE
)
seconds = time.perf_counter() - start

# Save the trained model and epoch measurements.
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
model.save(f"models/{name}.keras")
with open(f"results/{name}_history.json", "w") as file:
    json.dump({"history": history.history, "training_time": seconds}, file)
print("Saved", name)
