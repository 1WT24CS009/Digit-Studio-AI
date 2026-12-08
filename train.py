"""
Handwritten Character Recognition
MNIST + EMNIST using CNN
CodeAlpha Machine Learning Internship
"""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parent

MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)


# CNN MODEL

def build_model(num_classes):

    model = models.Sequential([

        layers.Input(shape=(28, 28, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.3),

        layers.Dense(num_classes, activation="softmax")

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# MNIST DIGIT RECOGNITION

def train_digits():

    print("\n========== MNIST DIGIT TRAINING ==========")

    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.mnist.load_data()
    )

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    model = build_model(10)

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1
    )

    loss, accuracy = model.evaluate(
        x_test, y_test, verbose=0
    )

    model.save(MODELS / "digit_cnn.keras")

    print("\nMNIST Test Accuracy:", accuracy * 100)

    return model, history, x_test, y_test, loss, accuracy


# EMNIST ALPHABET DATASET

def load_emnist():

    print("\n========== LOADING EMNIST LETTERS ==========")

    train_data, test_data = tfds.load(
        "emnist/letters",
        split=["train", "test"],
        as_supervised=True
    )

    def prepare(dataset):

        images = []
        labels = []

        for image, label in tfds.as_numpy(dataset):

            image = np.transpose(image, (1, 0, 2))

            images.append(image)

            labels.append(int(label) - 1)

        images = np.asarray(
            images, dtype="float32"
        ) / 255.0

        labels = np.asarray(labels, dtype="int64")

        return images, labels

    return prepare(train_data), prepare(test_data)


# ALPHABET CNN TRAINING

def train_alphabets():

    print("\n========== EMNIST ALPHABET TRAINING ==========")

    (x_train, y_train), (x_test, y_test) = load_emnist()

    model = build_model(26)

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1
    )

    loss, accuracy = model.evaluate(
        x_test, y_test, verbose=0
    )

    model.save(MODELS / "alphabet_cnn.keras")

    print("\nEMNIST Test Accuracy:", accuracy * 100)

    return model, history, x_test, y_test, loss, accuracy


# ACCURACY AND LOSS GRAPHS

def save_graph(history, name):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(name + " Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.savefig(
        OUTPUTS / f"{name.lower()}_accuracy.png"
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(name + " Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.savefig(
        OUTPUTS / f"{name.lower()}_loss.png"
    )

    plt.close()


# CONFUSION MATRIX

def save_confusion(model, x_test, y_test, name):

    predictions = np.argmax(
        model.predict(x_test, verbose=0),
        axis=1
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=range(10 if name == "Digit" else 26)
    )

    fig, ax = plt.subplots(figsize=(10, 10))

    display = ConfusionMatrixDisplay(matrix)

    display.plot(
        ax=ax,
        cmap="Purples",
        colorbar=False
    )

    plt.title(name + " Confusion Matrix")

    plt.savefig(
        OUTPUTS / f"{name.lower()}_confusion_matrix.png"
    )

    plt.close()


# MAIN FUNCTION

def main():

    print("\n==========================================")
    print(" HANDWRITTEN CHARACTER RECOGNITION SYSTEM")
    print(" MNIST + EMNIST + CNN")
    print("==========================================")

    # Train digit model

    digit = train_digits()

    save_graph(digit[1], "Digit")

    save_confusion(
        digit[0],
        digit[2],
        digit[3],
        "Digit"
    )

    # Train alphabet model

    alphabet = train_alphabets()

    save_graph(alphabet[1], "Alphabet")

    save_confusion(
        alphabet[0],
        alphabet[2],
        alphabet[3],
        "Alphabet"
    )

    # Save metrics

    metrics = {

        "digit_accuracy": float(digit[5]),
        "digit_loss": float(digit[4]),

        "alphabet_accuracy": float(alphabet[5]),
        "alphabet_loss": float(alphabet[4]),

        "epochs": 5

    }

    with open(
        OUTPUTS / "metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\n==========================================")
    print(" TRAINING COMPLETED SUCCESSFULLY!")
    print("==========================================")

    print("Models saved in models/")
    print("Performance graphs saved in outputs/")


if __name__ == "__main__":
    main()