import pandas as pd

from linear_regression.data.data_loader import data_loader
from linear_regression.data.data_checker import validate_dataset

from linear_regression.preprocessing.splitting import prepare_data
from linear_regression.preprocessing.missing_data import handle_missing_values
from linear_regression.preprocessing.encoding import encode_features
from linear_regression.preprocessing.scaling import scale_features

from linear_regression.models.linear_regression import fit, predict, calculate_l2_loss


def run_training_pipeline(
    file_path,
    target,
    test_size,
    missing_method="median",
    encoding_method="onehot",
    scaling_method="standardize",
    learning_rate=0.01,
    epochs=1000
):

    # 1. Load dataset
    data = data_loader(file_path)

    # 2. Validate dataset
    validate_dataset(data, target)

    # 3. Split features and target
    x_train, x_test, y_train, y_test = prepare_data(data, target, test_size=test_size)

    # 4. Handle missing values
    x_train = handle_missing_values(x_train, missing_method)
    x_test = handle_missing_values(x_test, missing_method)

    # 5. Encode categorical features
    x_train, x_test, encoder = encode_features(
    x_train,
    x_test,
    method=encoding_method
)

    # 6. Scale numerical features
    x_train_scaled, x_test_scaled, scaler = scale_features(
        x_train,
        x_test,
        scaling_method
    )

    # 7. Train model
    weights, bias, training_losses = fit(
        x_train_scaled,
        y_train,
        learning_rate,
        epochs
    )

    # 8. Make predictions
    y_predicted = predict(x_test_scaled, weights, bias)

    # 9. Calculate test loss
    test_loss = calculate_l2_loss(y_test, y_predicted)

    return {
        "weights": weights,
        "bias": bias,
        "encoder": encoder,
        "scaler": scaler,
        "predictions": y_predicted,
        "test_loss": test_loss,
        "training_losses": training_losses
    }


if __name__ == "__main__":
    results = run_training_pipeline(
        file_path="src/linear_regression/data/housing.csv",
        target="median_house_value",
        test_size=0.2
    )

    print("Initial Training Loss:", results["training_losses"][0])
    print("Final Training Loss:", results["training_losses"][-1])
    print("Test MSE:", results["test_loss"])