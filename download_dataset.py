from medmnist import PathMNIST

for split in ["train", "val", "test"]:
    dataset = PathMNIST(
        split=split,
        root="./data",
        download=True,
        size=28
    )

    print(f"{split}: {len(dataset)} samples")