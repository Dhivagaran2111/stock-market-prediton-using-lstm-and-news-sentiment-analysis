"""
Training and evaluation utilities
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self):
        """Initialize model evaluator"""
        pass
    
    def evaluate(self, y_true, y_pred):
        """
        Evaluate model performance
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with evaluation metrics
        """
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Calculate percentage errors
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }
        
        return metrics
    
    def print_metrics(self, metrics):
        """Print evaluation metrics"""
        print("\n" + "="*50)
        print("Model Evaluation Metrics")
        print("="*50)
        for key, value in metrics.items():
            if key == 'R2':
                print(f"{key}: {value:.4f}")
            elif key == 'MAPE':
                print(f"{key}: {value:.2f}%")
            else:
                print(f"{key}: ${value:.2f}")
        print("="*50 + "\n")


def plot_predictions(actual, predicted, dates=None, title="Stock Price Prediction", 
                     save_path=None):
    """
    Plot actual vs predicted stock prices
    
    Args:
        actual: Actual stock prices
        predicted: Predicted stock prices
        dates: Date labels (optional)
        title: Plot title
        save_path: Path to save the plot
    """
    plt.figure(figsize=(14, 6))
    
    if dates is not None:
        plt.plot(dates, actual, label='Actual Price', linewidth=2, alpha=0.8)
        plt.plot(dates, predicted, label='Predicted Price', linewidth=2, alpha=0.8, linestyle='--')
    else:
        plt.plot(actual, label='Actual Price', linewidth=2, alpha=0.8)
        plt.plot(predicted, label='Predicted Price', linewidth=2, alpha=0.8, linestyle='--')
    
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot training history (loss and MAE)
    
    Args:
        history: Training history from Keras model
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Model Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot MAE
    ax2.plot(history.history['mae'], label='Training MAE', linewidth=2)
    ax2.plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('MAE', fontsize=12)
    ax2.set_title('Model MAE', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()


def combine_sentiment_prediction(lstm_pred, sentiment_score, weight=0.1):
    """
    Combine LSTM prediction with sentiment analysis
    
    Args:
        lstm_pred: LSTM prediction (price)
        sentiment_score: Sentiment score (-1 to 1)
        weight: Weight for sentiment adjustment (0 to 1)
        
    Returns:
        Adjusted prediction
    """
    # Normalize sentiment to percentage change
    # Positive sentiment increases prediction, negative decreases
    sentiment_adjustment = sentiment_score * weight
    
    # Apply sentiment as a percentage change
    adjusted_pred = lstm_pred * (1 + sentiment_adjustment)
    
    return adjusted_pred
