from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np
from sklearn.model_selection import train_test_split
import config as c

# Download and unpack both archives once.
def prepare_data():
    folder = Path("data")
    if (folder / "UCI HAR Dataset").exists():
        return
    folder.mkdir(exist_ok=True)
    url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
    print("Downloading UCI HAR...")
    archive = folder / "har.zip"
    urlretrieve(url, archive)
    with ZipFile(archive) as outer:
        outer.extract("UCI HAR Dataset.zip", folder)
    with ZipFile(folder / "UCI HAR Dataset.zip") as inner:
        inner.extractall(folder)

# Read each sensor in x, y, z order.
def load_split(split):
    folder = Path("data/UCI HAR Dataset") / split
    signals = []
    for sensor in ["body_acc", "body_gyro", "total_acc"]:
        for axis in "xyz":
            file = folder / "Inertial Signals" / f"{sensor}_{axis}_{split}.txt"
            signals.append(np.loadtxt(file, dtype=np.float32))

    # Stack nine readings per step and number classes from zero.
    x = np.stack(signals, axis=-1)
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1
    return x, y

# Split only the official training windows.
def get_data():
    prepare_data()
    x, y = load_split("train")
    x_test, y_test = load_split("test")
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=c.VAL_FRACTION, random_state=c.SEED, shuffle=True
    )
    return x_train, y_train, x_val, y_val, x_test, y_test

# Check shapes and counts when running this file directly.
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    x, y, xv, yv, xt, yt = get_data()
    for name, inputs, labels in [("Train", x, y), ("Validation", xv, yv), ("Test", xt, yt)]:
        print(name, inputs.shape, labels.shape, np.bincount(labels))
        assert labels.min() == 0 and labels.max() == c.NUM_CLASSES - 1

    # Plot total acceleration for one window per activity.
    _, axes = plt.subplots(3, 2, figsize=(10, 7))
    for label, axis in enumerate(axes.flat):
        index = np.flatnonzero(y == label)[0]
        axis.plot(x[index, :, 6:9])
        axis.set_title(c.CLASS_NAMES[label])
    plt.tight_layout()
    plt.show()
