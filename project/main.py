"""
Main script for stock market prediction using LSTM and sentiment analysis
"""
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

from data_fetcher import StockDataFetcher
from news_sentiment import NewsSentimentAnalyzer
from lstm_model import StockLSTMPredictor
from trainer import ModelEvaluator, plot_predictions, plot_training_history, combine_sentiment_prediction


def main():
    parser = argparse.ArgumentParser(description='Stock Market Prediction using LSTM and Sentiment Analysis')
    parser.add_argument('--ticker', type=str, default='AAPL', help='Stock ticker symbol (default: AAPL)')
    parser.add_argument('--days', type=int, default=365, help='Number of days of historical data (default: 365)')
    parser.add_argument('--lookback', type=int, default=60, help='Lookback window for LSTM (default: 60)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training (default: 32)')
    parser.add_argument('--sentiment_weight', type=float, default=0.1, 
                       help='Weight for sentiment adjustment (default: 0.1)')
    parser.add_argument('--predict_days', type=int, default=5, 
                       help='Number of days to predict into the future (default: 5)')
    
    args = parser.parse_args()
    
    print("="*70)
    print(f"Stock Market Prediction: {args.ticker}")
    print("="*70)
    print(f"Historical data: {args.days} days")
    print(f"Lookback window: {args.lookback} days")
    print(f"Training epochs: {args.epochs}")
    print("="*70 + "\n")
    
    # Step 1: Fetch stock data
    print("Step 1: Fetching stock data...")
    data_fetcher = StockDataFetcher(args.ticker, period_days=args.days)
    stock_data = data_fetcher.fetch_data()
    
    # Get features
    features_df = data_fetcher.get_features()
    print(f"Data shape: {features_df.shape}")
    print(f"Date range: {features_df['Date'].min()} to {features_df['Date'].max()}\n")
    
    # Step 2: Fetch news and analyze sentiment
    print("Step 2: Fetching news and analyzing sentiment...")
    sentiment_analyzer = NewsSentimentAnalyzer(args.ticker)
    recent_sentiment = sentiment_analyzer.get_recent_sentiment_score()
    print(f"Recent sentiment score (7 days): {recent_sentiment:.4f}")
    if recent_sentiment > 0.1:
        print("→ Positive sentiment")
    elif recent_sentiment < -0.1:
        print("→ Negative sentiment")
    else:
        print("→ Neutral sentiment")
    print()
    
    # Step 3: Prepare LSTM model
    print("Step 3: Preparing LSTM model...")
    lstm_predictor = StockLSTMPredictor(lookback=args.lookback, features=['Close'])
    
    # Prepare training data
    X, y = lstm_predictor.prepare_data(features_df, target_col='Close')
    print(f"Training samples: {len(X)}")
    print(f"Input shape: {X.shape}\n")
    
    # Step 4: Train model
    print("Step 4: Training LSTM model...")
    history = lstm_predictor.train(
        X, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1
    )
    
    # Step 5: Evaluate on validation set
    print("\nStep 5: Evaluating model...")
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    y_val_pred = lstm_predictor.predict(X_val)
    y_val_actual = lstm_predictor.inverse_transform(y_val)
    y_val_pred_actual = lstm_predictor.inverse_transform(y_val_pred.flatten())
    
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(y_val_actual, y_val_pred_actual)
    evaluator.print_metrics(metrics)
    
    # Step 6: Make future predictions
    print(f"Step 6: Predicting next {args.predict_days} days...")
    last_sequence = features_df[['Close']].tail(args.lookback).values
    future_predictions_lstm = lstm_predictor.predict_future(last_sequence, days=args.predict_days)
    
    # Adjust with sentiment
    future_predictions_adjusted = []
    for pred in future_predictions_lstm:
        adjusted = combine_sentiment_prediction(pred, recent_sentiment, weight=args.sentiment_weight)
        future_predictions_adjusted.append(adjusted)
    
    future_predictions_adjusted = np.array(future_predictions_adjusted)
    
    print("\nFuture Predictions:")
    print("-" * 50)
    last_price = features_df['Close'].iloc[-1]
    print(f"Current Price: ${last_price:.2f}")
    print("\nLSTM-only Predictions:")
    for i, pred in enumerate(future_predictions_lstm, 1):
        change = ((pred - last_price) / last_price) * 100
        print(f"Day {i}: ${pred:.2f} ({change:+.2f}%)")
    
    print("\nSentiment-Adjusted Predictions:")
    for i, pred in enumerate(future_predictions_adjusted, 1):
        change = ((pred - last_price) / last_price) * 100
        print(f"Day {i}: ${pred:.2f} ({change:+.2f}%)")
    print("-" * 50)
    
    # Step 7: Visualization
    print("\nStep 7: Generating visualizations...")
    
    # Plot training history
    plot_training_history(history)
    
    # Plot validation predictions
    val_dates = features_df['Date'].tail(len(y_val_actual)).values
    plot_predictions(
        y_val_actual, 
        y_val_pred_actual,
        dates=val_dates,
        title=f"{args.ticker} - Model Predictions vs Actual (Validation Set)"
    )
    
    # Plot recent prices with future predictions
    plt.figure(figsize=(14, 6))
    
    # Recent actual prices
    recent_days = 60
    recent_data = features_df.tail(recent_days)
    plt.plot(recent_data['Date'], recent_data['Close'], 
             label='Historical Price', linewidth=2, alpha=0.8)
    
    # Future predictions
    future_dates = pd.date_range(
        start=features_df['Date'].iloc[-1] + timedelta(days=1),
        periods=args.predict_days,
        freq='D'
    )
    
    plt.plot(future_dates, future_predictions_lstm, 
             'o-', label='LSTM Prediction', linewidth=2, markersize=8, alpha=0.8)
    plt.plot(future_dates, future_predictions_adjusted, 
             's-', label='Sentiment-Adjusted Prediction', linewidth=2, markersize=8, alpha=0.8)
    
    plt.axvline(x=features_df['Date'].iloc[-1], color='red', linestyle='--', 
                linewidth=2, alpha=0.7, label='Today')
    
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.title(f'{args.ticker} - Stock Price Prediction (Last {recent_days} days + {args.predict_days} days forecast)', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)


if __name__ == "__main__":
    main()
