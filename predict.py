"""
Handwritten Digit and Alphabet Recognition
MNIST + EMNIST CNN
"""

from pathlib import Path
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent

DIGIT_MODEL = ROOT / "models" / "digit_cnn.keras"
ALPHABET_MODEL = ROOT / "models" / "alphabet_cnn.keras"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def prepare_image(image_path):

    image = Image.open(image_path).convert("L")
    image = ImageOps.autocontrast(image)

    arr = np.array(image)

    # Convert dark background to black
    if arr.mean() > 127:
        arr = 255 - arr

    # Find handwriting boundaries
    coords = np.argwhere(arr > 30)

    if len(coords) == 0:
        raise ValueError("No handwriting detected.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = arr[y_min:y_max + 1, x_min:x_max + 1]

    digit = Image.fromarray(cropped)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    final = Image.new("L", (28, 28), 0)

    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2

    final.paste(digit, (x, y))

    result = np.asarray(final, dtype="float32") / 255.0

    return result.reshape(1, 28, 28, 1)


def predict(image_path, character_type):

    image = prepare_image(image_path)

    if character_type == "digit":

        model_path = DIGIT_MODEL
        labels = [str(i) for i in range(10)]

    else:

        model_path = ALPHABET_MODEL
        labels = list(LETTERS)

        # EMNIST images require the same orientation
        # correction used during training.
        image = np.transpose(image, (0, 2, 1, 3))

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run train.py first."
        )

    model = tf.keras.models.load_model(model_path)

    probabilities = model.predict(image, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))

    print("\n========== PREDICTION ==========")
    print("Predicted character:", labels[predicted_index])
    print(
        "Confidence:",
        f"{probabilities[predicted_index] * 100:.2f}%"
    )

    print("\nClass probabilities:")

    for label, probability in zip(labels, probabilities):
        print(f"{label}: {probability * 100:.2f}%")


def main():

    parser = argparse.ArgumentParser(
        description="Handwritten Digit and Alphabet Recognition"
    )

    parser.add_argument(
        "image",
        help="Path to handwritten image"
    )

    parser.add_argument(
        "--type",
        choices=["digit", "alphabet"],
        required=True,
        help="Choose digit or alphabet recognition"
    )

    args = parser.parse_args()

    predict(args.image, args.type)


if __name__ == "__main__":
    main()