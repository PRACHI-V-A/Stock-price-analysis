# model.py
import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def fetch_data(self, ticker):
        # Fetch historical data from Yahoo Finance
        data = yf.download(ticker, start="2010-01-01", end="2023-01-01")
        data.reset_index(inplace=True)
        return data

    def train_arima(self, data):
        model = ARIMA(data['Close'], order=(5, 1, 0))
        model_fit = model.fit()
        return model_fit

    def arima_forecast(self, model_fit, steps=30):
        forecast = model_fit.forecast(steps)
        return forecast

    def train_lstm(self, data):
        # Prepare the data for LSTM
        dataset = data['Close'].values
        dataset = dataset.reshape(-1, 1)
        dataset = self.scaler.fit_transform(dataset)

        # Create training data
        train_size = int(len(dataset) * 0.8)
        train, test = dataset[0:train_size], dataset[train_size:len(dataset)]

        X_train, y_train = [], []
        for i in range(60, len(train)):
            X_train.append(train[i-60:i, 0])
            y_train.append(train[i, 0])
        X_train, y_train = np.array(X_train), np.array(y_train)

        # Reshape for LSTM
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

        # Create and fit the LSTM model
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
        model.add(LSTM(50, return_sequences=False))
        model.add(Dense(25))
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, batch_size=1, epochs=1)

        return model, train, test

    def lstm_forecast(self, model, test):
        # Prepare test data
        inputs = np.concatenate((train, test), axis=0)
        X_test = []
        for i in range(60, len(test)):
            X_test.append(inputs[i-60:i, 0])
        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

        # Predicting
        predicted_prices = model.predict(X_test)
        predicted_prices = self.scaler.inverse_transform(predicted_prices)
        return predicted_pricesr
