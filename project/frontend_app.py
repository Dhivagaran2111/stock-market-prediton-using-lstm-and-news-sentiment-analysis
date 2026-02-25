"""
Streamlit frontend for stock market prediction using LSTM and sentiment analysis.
"""
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from data_fetcher import StockDataFetcher
from lstm_model import StockLSTMPredictor
from news_sentiment import NewsSentimentAnalyzer
from trainer import ModelEvaluator, combine_sentiment_prediction

st.set_page_config(
    page_title="Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Market Prediction Dashboard")
st.caption("LSTM + news sentiment analysis for short-term forecasting")


@st.cache_data(show_spinner=False)
def load_stock_features(ticker: str, days: int) -> pd.DataFrame:
    fetcher = StockDataFetcher(ticker=ticker, period_days=days)
    fetcher.fetch_data()
    return fetcher.get_features()


@st.cache_data(show_spinner=False)
def load_sentiment_score(ticker: str) -> float:
    analyzer = NewsSentimentAnalyzer(ticker=ticker)
    return analyzer.get_recent_sentiment_score()


with st.sidebar:
    st.header("Model Settings")
    ticker = st.text_input("Stock ticker", value="AAPL").upper().strip()
    days = st.slider("Historical days", min_value=120, max_value=1000, value=365, step=5)
    lookback = st.slider("Lookback window", min_value=15, max_value=120, value=60, step=5)
    epochs = st.slider("Training epochs", min_value=5, max_value=100, value=20, step=5)
    batch_size = st.selectbox("Batch size", [16, 32, 64], index=1)
    predict_days = st.slider("Future prediction days", min_value=1, max_value=10, value=5)
    sentiment_weight = st.slider(
        "Sentiment weight",
        min_value=0.0,
        max_value=0.5,
        value=0.1,
        step=0.05,
    )
    run_button = st.button("🚀 Run prediction", use_container_width=True)

if not ticker:
    st.warning("Please enter a stock ticker to continue.")
    st.stop()

with st.spinner(f"Loading {ticker} data..."):
    feature_df = load_stock_features(ticker, days)

sentiment_score = load_sentiment_score(ticker)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ticker", ticker)
col2.metric("Rows (features)", len(feature_df))
col3.metric("Latest close", f"${feature_df['Close'].iloc[-1]:.2f}")
col4.metric("Sentiment score", f"{sentiment_score:.3f}")

st.subheader("Recent Market Data")
st.dataframe(feature_df.tail(10), use_container_width=True)

st.subheader("Historical Closing Price")
st.line_chart(feature_df.set_index("Date")["Close"], use_container_width=True)

if run_button:
    if len(feature_df) <= lookback + 5:
        st.error("Not enough historical data for the selected lookback window. Increase historical days.")
        st.stop()

    with st.spinner("Training LSTM model and generating predictions..."):
        predictor = StockLSTMPredictor(lookback=lookback, features=["Close"])
        X, y = predictor.prepare_data(feature_df, target_col="Close")

        history = predictor.train(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            shuffle=False,
        )

        y_val_pred = predictor.predict(X_val)
        y_val_actual = predictor.inverse_transform(y_val)
        y_val_pred_actual = predictor.inverse_transform(y_val_pred.flatten())

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(y_val_actual, y_val_pred_actual)

        last_sequence = feature_df[["Close"]].tail(lookback).values
        future_predictions_lstm = predictor.predict_future(last_sequence, days=predict_days)

        future_predictions_adjusted = np.array(
            [
                combine_sentiment_prediction(pred, sentiment_score, weight=sentiment_weight)
                for pred in future_predictions_lstm
            ]
        )

    st.success("Prediction complete.")

    st.subheader("Validation Metrics")
    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("RMSE", f"${metrics['RMSE']:.2f}")
    mcol2.metric("MAE", f"${metrics['MAE']:.2f}")
    mcol3.metric("R²", f"{metrics['R2']:.3f}")
    mcol4.metric("MAPE", f"{metrics['MAPE']:.2f}%")

    st.subheader("Training Curves")
    tdf = pd.DataFrame(
        {
            "loss": history.history.get("loss", []),
            "val_loss": history.history.get("val_loss", []),
            "mae": history.history.get("mae", []),
            "val_mae": history.history.get("val_mae", []),
        }
    )
    st.line_chart(tdf[["loss", "val_loss"]], use_container_width=True)
    st.line_chart(tdf[["mae", "val_mae"]], use_container_width=True)

    st.subheader("Forecast")
    recent_days = min(60, len(feature_df))
    recent_data = feature_df.tail(recent_days).copy()

    future_dates = pd.date_range(
        start=feature_df["Date"].iloc[-1] + timedelta(days=1),
        periods=predict_days,
        freq="D",
    )

    forecast_df = pd.DataFrame(
        {
            "Date": future_dates,
            "LSTM Prediction": future_predictions_lstm,
            "Sentiment-Adjusted": future_predictions_adjusted,
        }
    )

    combined_plot_df = pd.DataFrame(
        {
            "Date": pd.concat([recent_data["Date"], forecast_df["Date"]], ignore_index=True),
            "Historical": pd.concat(
                [recent_data["Close"], pd.Series([np.nan] * predict_days)],
                ignore_index=True,
            ),
            "LSTM Prediction": pd.concat(
                [pd.Series([np.nan] * recent_days), forecast_df["LSTM Prediction"]],
                ignore_index=True,
            ),
            "Sentiment-Adjusted": pd.concat(
                [pd.Series([np.nan] * recent_days), forecast_df["Sentiment-Adjusted"]],
                ignore_index=True,
            ),
        }
    ).set_index("Date")

    st.line_chart(combined_plot_df, use_container_width=True)
    st.dataframe(forecast_df, use_container_width=True)
else:
    st.info("Adjust settings in the sidebar and click **Run prediction** to start.")
