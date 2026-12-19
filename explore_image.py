import numpy as np

dataset = np.load("data/pathmnist.npz")

image = dataset["train_images"][0]
label = dataset["train_labels"][0]

print("Image shape:", image.shape)
print("Image label:", label)

print("First pixel:", image[0, 0])
print("Red channel:", image[0, 0, 0])
print("Green channel:", image[0, 0, 1])
print("Blue channel:", image[0, 0, 2])

print("Minimum pixel value:", image.min())
print("Maximum pixel value:", image.max())