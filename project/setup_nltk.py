"""
Script to download required NLTK data for TextBlob
Run this once before using the sentiment analysis features
"""
import nltk

def download_nltk_data():
    """Download required NLTK data"""
    try:
        print("Downloading NLTK data...")
        nltk.download('punkt', quiet=True)
        nltk.download('brown', quiet=True)
        print("✓ NLTK data downloaded successfully!")
    except Exception as e:
        print(f"Error downloading NLTK data: {str(e)}")
        print("You may need to install NLTK: pip install nltk")

if __name__ == "__main__":
    download_nltk_data()
