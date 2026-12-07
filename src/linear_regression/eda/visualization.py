import matplotlib.pyplot as plt
import seaborn as sns


def plot_histogram(data, column):
    plt.figure(figsize=(8, 5))
    plt.hist(data[column].dropna(), bins=30, edgecolor="black")

    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.title(f"Distribution of {column}")

    plt.show()


def plot_boxplot(data, column):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=data[column])

    plt.xlabel(column)
    plt.title(f"Boxplot of {column}")

    plt.show()


def plot_scatter(data, x_column, y_column):
    plt.figure(figsize=(8, 5))
    plt.scatter(data[x_column], data[y_column], alpha=0.5)

    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f"{x_column} vs {y_column}")

    plt.show()


def plot_correlation_heatmap(data):
    correlation = data.corr(numeric_only=True)

    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

    plt.title("Correlation Heatmap")
    plt.show()


def visualize_data(data, method, column=None, x_column=None, y_column=None):

    if method == "histogram":
        return plot_histogram(data, column)

    elif method == "boxplot":
        return plot_boxplot(data, column)

    elif method == "scatter":
        return plot_scatter(data, x_column, y_column)

    elif method == "heatmap":
        return plot_correlation_heatmap(data)

    else:
        raise ValueError("Invalid visualization method")