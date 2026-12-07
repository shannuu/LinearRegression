import pandas as pd


def calculate_mean(data):
    return data.mean(numeric_only=True)


def calculate_median(data):
    return data.median(numeric_only=True)


def calculate_mode(data):
    return data.mode(numeric_only=True).iloc[0]


def calculate_std(data):
    return data.std(numeric_only=True)


def calculate_variance(data):
    return data.var(numeric_only=True)


def calculate_summary(data):
    return data.describe()


def calculate_statistics(data):
    statistics = {
        "mean": calculate_mean(data),
        "median": calculate_median(data),
        "mode": calculate_mode(data),
        "standard_deviation": calculate_std(data),
        "variance": calculate_variance(data),
        "summary": calculate_summary(data)
    }

    return statistics
