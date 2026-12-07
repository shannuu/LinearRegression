# checks if the columns specified, exists or not.
def check_columns(data, target):
    if target not in data.columns:
        raise ValueError("Target column not found")

# checks whether the columns has any Nan values
def check_missing_values(data):
    missing = data.isnull().sum()

    if missing.sum() > 0:
        print("Missing values found:")
        print(missing[missing > 0])
    else:
        print("No missing values found.")

# checks the data type of the column, returns the non numeric columns
def check_data_types(data):
    non_numeric = data.select_dtypes(exclude=["number"]).columns

    if len(non_numeric) > 0:
        print("Non-numeric columns found:")
        print(list(non_numeric))
    else:
        print("All columns are numeric.")


# checks if there are any duplicates
def check_duplicates(data):
    duplicates = data.duplicated().sum()

    if duplicates > 0:
        print(f"Found {duplicates} duplicate rows.")
    else:
        print("No duplicate rows found.")

# validates the dataset
def validate_dataset(data, target):
    check_columns(data, target)
    check_missing_values(data)
    check_data_types(data)
    check_duplicates(data)