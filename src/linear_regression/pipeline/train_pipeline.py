import pandas as pd

from linear_regression.data.data_loader import data_loader
from linear_regression.data.data_checker import validate_dataset

from linear_regression.preprocessing.splitting import prepare_data
from linear_regression.preprocessing.missing_data import handle_missing_values
from linear_regression.preprocessing.encoding import encode_features
from linear_regression.preprocessing.scaling import scale_features

from linear_regression.models.linear_regression import fit, predict
from linear_regression.models.linear_regression import calculate_l2_loss


def run_training_pipeline(
    file_path,
    target,
    missing_method="median",
    encoding_method="onehot",
    scaling_method="standardize",
    learning_rate=0.01,
    iterations=1000
):

    # 1. Load dataset
    data = data_loader(file_path)

    # 2. Validate dataset
    validate_dataset(data, target)

    # 3. Split features and target
    x_train, x_test, y_train, y_test = prepare_data(data, target, test_size=0.2)

    # 4. Handle missing values
    x_train = handle_missing_values(x_train, missing_method)
    x_test = handle_missing_values(x_test, missing_method)

    # 5. Encode categorical features
    # Encoding integration will be added here.

    # 6. Scale numerical features
    x_train_scaled, x_test_scaled, scaler = scale_features(
        x_train,
        x_test,
        scaling_method
    )

    # 7. Train model
    weights, bias = fit(
        x_train_scaled,
        y_train,
        learning_rate,
        iterations
    )

    # 8. Make predictions
    y_predicted = predict(x_test_scaled, weights, bias)

    # 9. Calculate test cost
    test_cost = calculate_l2_loss(y_test, y_predicted)

    return {
        "weights": weights,
        "bias": bias,
        "scaler": scaler,
        "predictions": y_predicted,
        "test_mse": test_cost
    }


if __name__ == "__main__":
    results = run_training_pipeline(
        file_path="src/linear_regression/data/housing.csv",
        target="median_house_value"
    )

    print("Test MSE:", results["test_mse"])