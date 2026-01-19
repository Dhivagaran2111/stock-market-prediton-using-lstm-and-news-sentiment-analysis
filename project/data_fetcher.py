"""
Module for fetching stock market data using yfinance
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np


class StockDataFetcher:
    def __init__(self, ticker, period_days=365):
        """
        Initialize stock data fetcher
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            period_days: Number of days of historical data to fetch
        """
        self.ticker = ticker
        self.period_days = period_days
        self.stock_data = None
        
    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=self.period_days)
            
            stock = yf.Ticker(self.ticker)
            self.stock_data = stock.history(start=start_date, end=end_date)
            
            if self.stock_data.empty:
                raise ValueError(f"No data found for ticker {self.ticker}")
            
            # Reset index to have Date as a column
            self.stock_data.reset_index(inplace=True)
            
            print(f"Successfully fetched {len(self.stock_data)} days of data for {self.ticker}")
            return self.stock_data
            
        except Exception as e:
            print(f"Error fetching data: {str(e)}")
            raise
    
    def get_closing_prices(self):
        """Get closing prices as a numpy array"""
        if self.stock_data is None:
            self.fetch_data()
        return self.stock_data['Close'].values
    
    def get_features(self):
        """
        Extract features including technical indicators
        
        Returns:
            DataFrame with features: Open, High, Low, Close, Volume, 
            Moving averages, RSI, etc.
        """
        if self.stock_data is None:
            self.fetch_data()
        
        df = self.stock_data.copy()
        
        # Calculate technical indicators
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        
        # RSI calculation
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Price change percentage
        df['Price_Change'] = df['Close'].pct_change()
        
        # Volume change
        df['Volume_Change'] = df['Volume'].pct_change()
        
        # Drop rows with NaN values
        df = df.dropna()
        
        return df
    
    def get_date_range(self):
        """Get the date range of the fetched data"""
        if self.stock_data is None:
            self.fetch_data()
        return self.stock_data['Date'].min(), self.stock_data['Date'].max()
