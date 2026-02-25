# Stock Market Prediction using LSTM and Sentiment Analysis

This project combines LSTM neural networks with news sentiment analysis to predict stock market prices.

## Features

- **LSTM Model**: Uses Long Short-Term Memory networks to learn patterns from historical stock prices
- **Sentiment Analysis**: Analyzes news articles using VADER sentiment analyzer to gauge market sentiment
- **News API Integration**: Fetches relevant news articles for the stock ticker
- **Hybrid Prediction**: Combines technical analysis (LSTM) with sentiment analysis for more accurate predictions

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up News API (optional but recommended):
   - Get a free API key from [NewsAPI.org](https://newsapi.org/)
   - Create a `.env` file in the project root:
   ```
   NEWS_API_KEY=your_api_key_here
   ```

3. Download NLTK data (for TextBlob):
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('brown')"
```

## Usage

Basic usage:
```bash
python main.py --ticker AAPL --days 60
```

Parameters:
- `--ticker`: Stock ticker symbol (default: AAPL)
- `--days`: Number of days of historical data to fetch (default: 365)
- `--lookback`: Lookback window for LSTM (default: 60)
- `--epochs`: Number of training epochs (default: 50)

Example:
```bash
python main.py --ticker TSLA --days 365 --lookback 60 --epochs 100
```



## Frontend Dashboard (Streamlit)

Run the interactive frontend with:
```bash
streamlit run frontend_app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`) to:
- Configure ticker, lookback, epochs, and sentiment weight
- Train the model from the browser
- See validation metrics and forecast charts

## How It Works

1. **Data Collection**: Fetches historical stock prices and recent news articles
2. **Feature Engineering**: Creates technical indicators and sentiment scores
3. **LSTM Training**: Trains an LSTM model on historical price data
4. **Sentiment Integration**: Combines LSTM predictions with sentiment scores
5. **Visualization**: Displays predictions vs actual prices

## Files

- `main.py`: Main script to run predictions
- `data_fetcher.py`: Fetches stock data using yfinance
- `news_sentiment.py`: Fetches news and performs sentiment analysis
- `lstm_model.py`: LSTM model implementation
- `trainer.py`: Model training and evaluation utilities

## Note

This is for educational purposes only. Stock market predictions are inherently uncertain and this tool should not be used for actual trading decisions without proper risk management.
