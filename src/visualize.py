import numpy as np
import matplotlib.pyplot as plt

def plot_predictions(model, x_test, y_test, n=25):
    idxs = np.random.choice(len(x_test), n, replace=False)
    preds = model.predict(x_test[idxs])

    plt.figure(figsize=(8, 8))
    for i, idx in enumerate(idxs):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x_test[idx].squeeze(), cmap="gray")

        true = y_test[idx].argmax()
        pred = preds[i].argmax()
        color = "green" if true == pred else "red"

        plt.title(f"T:{true} P:{pred}", color=color)
        plt.axis("off")

    plt.tight_layout()
    plt.show()
