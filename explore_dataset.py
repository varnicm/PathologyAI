import numpy as np

dataset = np.load("data/pathmnist.npz")

for key in dataset.files:
    print(
        key,
        "Shape:", dataset[key].shape,
        "Type:", dataset[key].dtype
    )