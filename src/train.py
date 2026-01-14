import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from models import build_functional_model

def load_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train[..., None] / 255.0
    x_test = x_test[..., None] / 255.0
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)
    return x_train, y_train, x_test, y_test

def main():
    x_train, y_train, x_test, y_test = load_data()

    model = build_functional_model(
        input_shape=(28, 28, 1),
        num_classes=10
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(x_train, y_train, epochs=5, batch_size=64)
    model.evaluate(x_test, y_test)

if __name__ == "__main__":
    main()
