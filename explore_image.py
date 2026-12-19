import numpy as np
import matplotlib.pyplot as plt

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




fig, axes = plt.subplots(1, 4, figsize=(12, 4))

axes[0].imshow(image)
axes[0].set_title("Original")

axes[1].imshow(image[:, :, 0], cmap="Reds", vmin=0, vmax=255)
axes[1].set_title("Red channel")

axes[2].imshow(image[:, :, 1], cmap="Greens", vmin=0, vmax=255)
axes[2].set_title("Green channel")

axes[3].imshow(image[:, :, 2], cmap="Blues", vmin=0, vmax=255)
axes[3].set_title("Blue channel")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("image_channels.png", dpi=150)
plt.close()