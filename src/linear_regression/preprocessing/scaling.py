from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

def normalize_data(x_train, x_test):
    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler

def standardize_data(x_train, x_test):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler

def scale_features(x_train, x_test, method="standardize"):
    if method == "standardize":
        return standardize_data(x_train, x_test)
    elif method == "normalize":
        return normalize_data(x_train, x_test)
    else:
        raise ValueError("Invalid scaling method")