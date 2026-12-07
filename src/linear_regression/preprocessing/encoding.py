import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder


def ordinal_encode(data, column, categories=None):

    encoder = OrdinalEncoder(
        categories=categories if categories else "auto",
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    data[column] = encoder.fit_transform(data[[column]])

    return data, encoder

def one_hot_encode(data, column):
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(data[[column]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out([column]),
        index=data.index
    )

    data = data.drop(columns=[column])
    data = pd.concat([data, encoded_df], axis=1)

    return data, encoder


def target_encode(data, column, target):

    means = data.groupby(column)[target].mean()

    data[column] = data[column].map(means)

    return data, means

def encode_features(data, column, method="onehot", target=None, categories=None):

    if method == "onehot":
        return one_hot_encode(data, column)

    elif method == "ordinal":
        return ordinal_encode(data, column, categories)

    elif method == "target":
        if target is None:
            raise ValueError("Target column must be provided for target encoding")

        return target_encode(data, column, target)

    else:
        raise ValueError("Invalid encoding method")