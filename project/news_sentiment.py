"""
Module for fetching news articles and performing sentiment analysis
"""
import os
import requests
from datetime import datetime, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


class NewsSentimentAnalyzer:
    def __init__(self, ticker):
        """
        Initialize news sentiment analyzer
        
        Args:
            ticker: Stock ticker symbol
        """
        self.ticker = ticker
        self.api_key = os.getenv('NEWS_API_KEY', '')
        self.analyzer = SentimentIntensityAnalyzer()
        self.base_url = 'https://newsapi.org/v2/everything'
        
    def fetch_news(self, days_back=30, max_articles=100):
        """
        Fetch news articles related to the stock ticker
        
        Args:
            days_back: Number of days to look back for news
            max_articles: Maximum number of articles to fetch
            
        Returns:
            List of article dictionaries
        """
        if not self.api_key:
            print("Warning: NEWS_API_KEY not found. Using mock data for demonstration.")
            return self._generate_mock_news()
        
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            params = {
                'q': self.ticker,
                'from': start_date.strftime('%Y-%m-%d'),
                'to': end_date.strftime('%Y-%m-%d'),
                'sortBy': 'publishedAt',
                'pageSize': min(max_articles, 100),
                'apiKey': self.api_key,
                'language': 'en'
            }
            
            response = requests.get(self.base_url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                articles = data.get('articles', [])
                print(f"Fetched {len(articles)} news articles for {self.ticker}")
                return articles
            else:
                print(f"Error fetching news: {response.status_code} - {response.text}")
                return self._generate_mock_news()
                
        except Exception as e:
            print(f"Error fetching news: {str(e)}")
            print("Using mock data for demonstration.")
            return self._generate_mock_news()
    
    def _generate_mock_news(self):
        """Generate mock news data for demonstration when API is not available"""
        return [
            {
                'title': f'Positive outlook for {self.ticker}',
                'description': f'Analysts are bullish on {self.ticker} stock performance',
                'publishedAt': (datetime.now() - timedelta(days=i)).isoformat()
            }
            for i in range(10)
        ]
    
    def analyze_sentiment(self, text):
        """
        Analyze sentiment of a text using VADER
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with sentiment scores (compound, pos, neu, neg)
        """
        if not text:
            return {'compound': 0.0, 'pos': 0.0, 'neu': 1.0, 'neg': 0.0}
        
        scores = self.analyzer.polarity_scores(text)
        return scores
    
    def get_daily_sentiment(self, days_back=30):
        """
        Get daily sentiment scores from news articles
        
        Args:
            days_back: Number of days to analyze
            
        Returns:
            DataFrame with date and sentiment scores
        """
        articles = self.fetch_news(days_back=days_back)
        
        sentiment_data = []
        
        for article in articles:
            # Combine title and description for sentiment analysis
            text = f"{article.get('title', '')} {article.get('description', '')}"
            sentiment = self.analyze_sentiment(text)
            
            # Parse published date
            try:
                pub_at = article.get('publishedAt', '')
                if pub_at:
                    # Handle ISO format with Z timezone
                    pub_at = pub_at.replace('Z', '+00:00')
                    pub_date = datetime.fromisoformat(pub_at).date()
                else:
                    pub_date = datetime.now().date()
            except (ValueError, AttributeError):
                pub_date = datetime.now().date()
            
            sentiment_data.append({
                'Date': pub_date,
                'compound': sentiment['compound'],
                'positive': sentiment['pos'],
                'neutral': sentiment['neu'],
                'negative': sentiment['neg'],
                'title': article.get('title', '')
            })
        
        if not sentiment_data:
            # Return default neutral sentiment if no articles found
            today = datetime.now().date()
            return pd.DataFrame({
                'Date': [today],
                'compound': [0.0],
                'positive': [0.0],
                'neutral': [1.0],
                'negative': [0.0]
            })
        
        df = pd.DataFrame(sentiment_data)
        
        # Group by date and calculate average sentiment
        daily_sentiment = df.groupby('Date').agg({
            'compound': 'mean',
            'positive': 'mean',
            'neutral': 'mean',
            'negative': 'mean'
        }).reset_index()
        
        # Sort by date
        daily_sentiment = daily_sentiment.sort_values('Date')
        daily_sentiment.reset_index(drop=True, inplace=True)
        
        return daily_sentiment
    
    def get_recent_sentiment_score(self):
        """
        Get overall sentiment score for recent news (last 7 days)
        
        Returns:
            Float between -1 (very negative) and 1 (very positive)
        """
        daily_sentiment = self.get_daily_sentiment(days_back=7)
        
        if daily_sentiment.empty:
            return 0.0
        
        # Weight recent days more heavily
        recent_sentiment = daily_sentiment.tail(7)['compound'].mean()
        return recent_sentiment
