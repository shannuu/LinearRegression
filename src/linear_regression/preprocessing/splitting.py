import pandas as pd
from sklearn.model_selection import train_test_split

def separate_feature_target(data, target):
    x = data.drop(columns=target)
    y = data[target]
    return x,y

def split_data(x, y, test_size):
    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=test_size, random_state=42)
    return x_train, x_test, y_train, y_test

def prepare_data(data, target, test_size):
    x,y = separate_feature_target(data, target)
    x_train, x_test, y_train, y_test = split_data(x,y,test_size)
    return x_train, x_test, y_train, y_test