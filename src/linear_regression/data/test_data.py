from data_loader import data_loader
from data_checker import validate_dataset

data = data_loader("housing.csv")
validate_dataset(data, target="median_house_value")