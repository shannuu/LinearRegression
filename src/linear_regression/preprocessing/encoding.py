
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def encode_features(x_train, x_test, method="onehot"):

    # Automatically identify categorical columns
    categorical_columns = x_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if not categorical_columns:
        return x_train, x_test, None

    # One-Hot Encoding
    if method == "onehot":

        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore"
        )

        train_encoded = encoder.fit_transform(
            x_train[categorical_columns]
        )

        test_encoded = encoder.transform(
            x_test[categorical_columns]
        )

        feature_names = encoder.get_feature_names_out(
            categorical_columns
        )

        train_encoded = pd.DataFrame(
            train_encoded,
            columns=feature_names,
            index=x_train.index
        )

        test_encoded = pd.DataFrame(
            test_encoded,
            columns=feature_names,
            index=x_test.index
        )

    # Ordinal Encoding
    elif method == "ordinal":

        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

        train_encoded = pd.DataFrame(
            encoder.fit_transform(x_train[categorical_columns]),
            columns=categorical_columns,
            index=x_train.index
        )

        test_encoded = pd.DataFrame(
            encoder.transform(x_test[categorical_columns]),
            columns=categorical_columns,
            index=x_test.index
        )

    else:
        raise ValueError("Invalid encoding method")

    # Remove original categorical columns
    x_train = x_train.drop(columns=categorical_columns)
    x_test = x_test.drop(columns=categorical_columns)

    # Combine numerical and encoded features
    x_train = pd.concat([x_train, train_encoded], axis=1)
    x_test = pd.concat([x_test, test_encoded], axis=1)

    return x_train, x_test, encoder
