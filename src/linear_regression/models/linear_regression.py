import numpy as np
import pandas as pd

def initialize_parameters(data):
    weights = np.zeros(data.shape[1])
    bias = 0
    return weights,bias

def predict(data, weights, bias):
    predictions = np.dot(data, weights) + bias
    return predictions

def calculate_l2_loss(y_actual, y_predicted):
    mse = np.mean((y_predicted - y_actual)**2)
    return mse

def calculate_gradients(data, y_actual, y_predicted):
    n = len(y_actual)

    error = y_actual - y_predicted

    dw = (-2/n) * np.dot(data.T, error)
    db = (-2/n) * np.sum(error)

    return dw, db


def fit(data, y_actual, learning_rate=0.01, epochs=1000):

    weights, bias = initialize_parameters(data)

    training_losses = []

    for i in range(epochs):

        # Predictions
        y_predicted = predict(data, weights, bias)

        # Calculate gradients
        dw, db = calculate_gradients(data, y_actual, y_predicted)

        # Update parameters
        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db

        # Calculate loss after parameter updates
        updated_predictions = predict(data, weights, bias)
        loss = calculate_l2_loss(y_actual, updated_predictions)

        training_losses.append(loss)

    return weights, bias, training_losses
