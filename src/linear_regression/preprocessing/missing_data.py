def remove_missing_rows(data):
    return data.dropna()

def fill_median_values(data):
    return data.fillna(data.median(numeric_only=True))

def fill_mean_values(data):
    return data.fillna(data.mean(numeric_only=True))

def handle_missing_values(data, handle_type):
    if handle_type == "remove":
        return remove_missing_rows(data)
    elif handle_type == "median":
        return fill_median_values(data)
    elif handle_type == "mean":
        return fill_mean_values(data)
    else:
        raise ValueError("Invalid missing value handling method")