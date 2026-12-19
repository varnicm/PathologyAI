import numpy as np
from medmnist import INFO

dataset = np.load("data/pathmnist.npz")

labels = dataset["train_labels"].flatten()
class_names = INFO["pathmnist"]["label"]

unique_labels, counts = np.unique(labels, return_counts=True)

for label, count in zip(unique_labels, counts):
    print(
        f"Class {label}: "
        f"{class_names[str(label)]:25s} "
        f"{count:6d} samples "
        f"({count / len(labels):.2%})"
    )