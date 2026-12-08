
import numpy as np
import matplotlib.pyplot as plt


def plot_training_loss(training_losses):
    plt.figure(figsize=(8, 5))

    plt.plot(range(1, len(training_losses) + 1), training_losses)
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss")
    plt.title("Training Loss Curve")
    plt.grid(True)
    plt.show()


def plot_actual_vs_predicted(y_actual, y_predicted):
    plt.figure(figsize=(8, 5))

    plt.scatter(y_actual, y_predicted, alpha=0.5)

    # Reference line representing perfect predictions
    min_value = min(np.min(y_actual), np.min(y_predicted))
    max_value = max(np.max(y_actual), np.max(y_predicted))

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title("Actual vs Predicted Values")

    plt.grid(True)
    plt.show()


def plot_residuals(y_actual, y_predicted):
    residuals = y_actual - y_predicted

    plt.figure(figsize=(8, 5))

    plt.scatter(y_predicted, residuals, alpha=0.5)

    # Reference line at zero residual
    plt.axhline(y=0, linestyle="--")

    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")

    plt.grid(True)
    plt.show()


def plot_residual_distribution(y_actual, y_predicted):
    residuals = y_actual - y_predicted

    plt.figure(figsize=(8, 5))

    plt.hist(residuals, bins=30, edgecolor="black")

    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

    plt.grid(True)
    plt.show()
