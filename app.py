# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model import StockPredictor

# Set the title of the app
st.title("Stock Price Prediction App")

# Input stock ticker
ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT)", "AAPL")

if st.button("Predict"):
    predictor = StockPredictor()

    # Fetch historical data
    data = predictor.fetch_data(ticker)
    st.write("Historical Data:")
    st.line_chart(data['Close'])

    # Train ARIMA model
    arima_model = predictor.train_arima(data)
    arima_forecast = predictor.arima_forecast(arima_model)

    # Train LSTM model
    lstm_model, train, test = predictor.train_lstm(data)
    lstm_forecast = predictor.lstm_forecast(lstm_model, test)

    # Plotting the results
    st.subheader("Forecast Comparison")
    plt.figure(figsize=(14, 7))
    plt.plot(data['Close'], label='Historical Prices', color='blue')
    plt.plot(pd.Series(arima_forecast, index=pd.date_range(start=data['Close'].index[-1] + pd.Timedelta(days=1), periods=len(arima_forecast), freq='B')), label='ARIMA Forecast', color='orange')
    plt.plot(pd.Series(lstm_forecast.flatten(), index=pd.date_range(start=data['Close'].index[-1] + pd.Timedelta(days=1), periods=len(lstm_forecast), freq='B')), label='LSTM Forecast', color='green')
    plt.title(f'Stock Price Forecast for {ticker}')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(plt)

# Run the app with: streamlit run app.py