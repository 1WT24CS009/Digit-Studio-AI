"""
DIGIT STUDIO AI
Handwriting Validation Model

1 = Handwritten character
0 = Non-handwritten image

Uses:
- MNIST handwritten digits
- EMNIST handwritten letters
- CIFAR-10 photographs
- Synthetic printed text
"""

import os
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

IMG_SIZE = 32
BATCH_SIZE = 128
EPOCHS = 8

print("\n====================================")
print(" DIGIT STUDIO AI - VALIDATION MODEL")
print("====================================\n")


# --------------------------------------------------
# 2. LOAD HANDWRITTEN DIGITS (MNIST)
# --------------------------------------------------

print("Loading MNIST handwritten digits...")

(x_mnist, _), _ = tf.keras.datasets.mnist.load_data()

x_mnist = tf.image.resize(
    x_mnist[..., np.newaxis],
    (IMG_SIZE, IMG_SIZE)
).numpy()

x_mnist = np.clip(x_mnist, 0, 255).astype("uint8")


# --------------------------------------------------
# 3. LOAD HANDWRITTEN LETTERS (EMNIST)
# --------------------------------------------------

print("Loading EMNIST handwritten letters...")

emnist, info = tfds.load(
    "emnist/letters",
    split="train",
    as_supervised=True,
    with_info=True
)

emnist_images = []

for image, label in tfds.as_numpy(emnist):
    emnist_images.append(image)

    if len(emnist_images) >= 30000:
        break

x_emnist = np.array(emnist_images)

x_emnist = tf.image.resize(
    x_emnist,
    (IMG_SIZE, IMG_SIZE)
).numpy()

x_emnist = np.clip(x_emnist, 0, 255).astype("uint8")


# --------------------------------------------------
# 4. LOAD PHOTOGRAPHS (CIFAR-10)
# --------------------------------------------------

print("Loading CIFAR-10 photographs...")

(x_cifar, _), _ = tf.keras.datasets.cifar10.load_data()

x_cifar = tf.image.rgb_to_grayscale(x_cifar)

x_cifar = tf.image.resize(
    x_cifar,
    (IMG_SIZE, IMG_SIZE)
).numpy()

x_cifar = np.clip(x_cifar, 0, 255).astype("uint8")


# --------------------------------------------------
# 5. GENERATE PRINTED TEXT SAMPLES
# --------------------------------------------------

print("Generating printed text samples...")

def generate_printed_text(number=10000):

    samples = []

    characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    for _ in range(number):

        image = Image.new(
            "L",
            (IMG_SIZE, IMG_SIZE),
            color=255
        )

        draw = ImageDraw.Draw(image)

        text = np.random.choice(list(characters))

        font = ImageFont.load_default()

        draw.text(
            (9, 7),
            text,
            fill=0,
            font=font
        )

        samples.append(np.array(image))

    return np.array(samples)[..., np.newaxis]


x_printed = generate_printed_text()


# --------------------------------------------------
# 6. PREPARE TRAINING DATA
# --------------------------------------------------

print("Preparing training data...")

# Positive samples: handwritten digits and letters
x_handwriting = np.concatenate(
    [x_mnist, x_emnist],
    axis=0
)

# Negative samples: photographs and printed text
x_non_handwriting = np.concatenate(
    [x_cifar, x_printed],
    axis=0
)

# Balance the two classes
sample_count = min(
    len(x_handwriting),
    len(x_non_handwriting)
)

x_handwriting = x_handwriting[:sample_count]
x_non_handwriting = x_non_handwriting[:sample_count]

# Combine images
X = np.concatenate(
    [x_handwriting, x_non_handwriting],
    axis=0
)

# Labels:
# 1 = Handwriting
# 0 = Non-handwriting

y = np.concatenate([
    np.ones(sample_count),
    np.zeros(sample_count)
])

# Shuffle dataset
indices = np.random.permutation(len(X))

X = X[indices]
y = y[indices]

print("Total images:", len(X))


# --------------------------------------------------
# 7. TRAIN-VALIDATION SPLIT
# --------------------------------------------------

split = int(len(X) * 0.80)

X_train = X[:split]
y_train = y[:split]

X_val = X[split:]
y_val = y[split:]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# --------------------------------------------------
# 8. BUILD CNN MODEL
# --------------------------------------------------

print("\nBuilding validation CNN...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1)
    ),

    tf.keras.layers.Rescaling(1.0 / 255),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128, (3, 3),
        activation="relu",
        padding="same"
    ),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# --------------------------------------------------
# 9. COMPILE MODEL
# --------------------------------------------------

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]
)


model.summary()


# --------------------------------------------------
# 10. TRAIN MODEL
# --------------------------------------------------

print("\nStarting validation model training...\n")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    verbose=1
)


# --------------------------------------------------
# 11. SAVE MODEL
# --------------------------------------------------

model_path = "models/validation_cnn.keras"

model.save(model_path)

print("\n====================================")
print(" VALIDATION MODEL TRAINING COMPLETE")
print("====================================")

print("\nModel saved successfully at:")
print(model_path)

print(
    "\nFinal training accuracy:",
    round(history.history["accuracy"][-1] * 100, 2),
    "%"
)

print(
    "Final validation accuracy:",
    round(history.history["val_accuracy"][-1] * 100, 2),
    "%"
)

print("\nYour validation model is ready!")