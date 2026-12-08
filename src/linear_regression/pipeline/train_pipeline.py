from linear_regression.data.data_loader import data_loader
from linear_regression.data.data_checker import validate_dataset

from linear_regression.preprocessing.splitting import prepare_data
from linear_regression.preprocessing.missing_data import handle_missing_values
from linear_regression.preprocessing.encoding import encode_features
from linear_regression.preprocessing.scaling import scale_features

from linear_regression.models.linear_regression import fit, predict
from linear_regression.evaluation.metrics import evaluate_model
from linear_regression.evaluation.visualization import plot_training_loss, plot_actual_vs_predicted, plot_residuals, plot_residual_distribution

def run_training_pipeline(
    file_path,
    target,
    test_size=0.2,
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
    x_train, x_test, y_train, y_test = prepare_data(
        data,
        target,
        test_size=test_size
    )

    # 4. Handle missing values
    x_train = handle_missing_values(x_train, missing_method)
    x_test = handle_missing_values(x_test, missing_method)

    # 5. Encode categorical features
    x_train, x_test, encoder = encode_features(
        x_train,
        x_test,
        method=encoding_method
    )

    # 6. Scale features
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

    # 8. Generate predictions
    y_predicted = predict(x_test_scaled, weights, bias)

    return {
        "weights": weights,
        "bias": bias,
        "encoder": encoder,
        "scaler": scaler,
        "y_test": y_test,
        "predictions": y_predicted,
        "training_losses": training_losses
    }


results = run_training_pipeline(
    file_path="data/housing.csv",
    target="median_house_value",
    test_size=0.2,
)

evaluation_results = evaluate_model(results["y_test"], results["predictions"])

plot_training_loss(results["training_losses"])
plot_actual_vs_predicted(results["y_test"], results["predictions"])
plot_residuals(results["y_test"], results["predictions"])
plot_residual_distribution(results["y_test"], results["predictions"])