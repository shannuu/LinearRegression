
import numpy as np


def calculate_mse(y_actual, y_predicted):
    mse = np.mean((y_actual - y_predicted) ** 2)
    return mse


def calculate_rmse(y_actual, y_predicted):
    mse = calculate_mse(y_actual, y_predicted)
    rmse = np.sqrt(mse)
    return rmse


def calculate_mae(y_actual, y_predicted):
    mae = np.mean(np.abs(y_actual - y_predicted))
    return mae


def calculate_r2(y_actual, y_predicted):
    ss_res = np.sum((y_actual - y_predicted) ** 2)
    mean_actual = np.mean(y_actual)
    ss_total = np.sum((y_actual - mean_actual) ** 2)

    if ss_total == 0:
        raise ValueError("R-squared is undefined when actual values are constant.")

    r2 = 1 - (ss_res / ss_total)
    return r2


def evaluate_model(y_actual, y_predicted):
    results = {
        "MSE": calculate_mse(y_actual, y_predicted),
        "RMSE": calculate_rmse(y_actual, y_predicted),
        "MAE": calculate_mae(y_actual, y_predicted),
        "R2": calculate_r2(y_actual, y_predicted)
    }

    return results
