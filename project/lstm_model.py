"""
LSTM model for stock price prediction
"""
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class StockLSTMPredictor:
    def __init__(self, lookback=60, features=['Close']):
        """
        Initialize LSTM predictor
        
        Args:
            lookback: Number of time steps to look back
            features: List of feature columns to use
        """
        self.lookback = lookback
        self.features = features
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.history = None
        
    def prepare_data(self, data, target_col='Close'):
        """
        Prepare data for LSTM training
        
        Args:
            data: DataFrame or array with stock data
            target_col: Column name to predict
            
        Returns:
            X, y: Features and targets ready for LSTM
        """
        if isinstance(data, pd.DataFrame):
            # Select features
            if target_col not in data.columns:
                raise ValueError(f"Target column '{target_col}' not found in data")
            
            # Use specified features plus target
            feature_cols = [col for col in self.features if col in data.columns]
            if target_col not in feature_cols:
                feature_cols.append(target_col)
            
            df = data[feature_cols].copy()
            values = df.values
        else:
            # If data is array-like
            values = np.array(data).reshape(-1, 1)
            if len(self.features) > 1:
                raise ValueError("Multiple features specified but data is 1D array")
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(values)
        
        X, y = [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i - self.lookback:i])
            y.append(scaled_data[i, -1])  # Last column is the target
        
        X, y = np.array(X), np.array(y)
        
        return X, y
    
    def build_model(self, input_shape):
        """
        Build LSTM model architecture
        
        Args:
            input_shape: Shape of input data (lookback, n_features)
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        return model
    
    def train(self, X, y, validation_split=0.2, epochs=50, batch_size=32, verbose=1):
        """
        Train the LSTM model
        
        Args:
            X: Feature data
            y: Target data
            validation_split: Fraction of data to use for validation
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, shuffle=False
        )
        
        # Build model
        input_shape = (X.shape[1], X.shape[2])
        self.model = self.build_model(input_shape)
        
        # Train model
        print(f"Training LSTM model with {len(X_train)} samples...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            shuffle=False
        )
        
        print("Model training completed!")
        return self.history
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X: Input data
            
        Returns:
            Predicted values (scaled)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        return self.model.predict(X, verbose=0)
    
    def predict_future(self, last_sequence, days=1):
        """
        Predict future stock prices
        
        Args:
            last_sequence: Last lookback sequence of data
            days: Number of days to predict ahead
            
        Returns:
            Array of predicted prices
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        # Scale the input sequence
        last_sequence_scaled = self.scaler.transform(last_sequence)
        last_sequence_scaled = last_sequence_scaled.reshape(1, self.lookback, -1)
        
        predictions = []
        current_sequence = last_sequence_scaled.copy()
        
        for _ in range(days):
            # Predict next value
            next_pred = self.model.predict(current_sequence, verbose=0)
            predictions.append(next_pred[0, 0])
            
            # Update sequence for next prediction
            # Shift sequence and append prediction
            new_sequence = np.append(current_sequence[0, 1:], next_pred, axis=0)
            current_sequence = new_sequence.reshape(1, self.lookback, -1)
        
        # Inverse transform predictions
        # Create dummy array for inverse transform
        try:
            if hasattr(self.scaler, 'n_features_in_'):
                n_features = self.scaler.n_features_in_
            elif hasattr(self.scaler, 'feature_names_in_'):
                n_features = len(self.scaler.feature_names_in_)
            else:
                n_features = 1
        except:
            n_features = 1
        
        dummy = np.zeros((len(predictions), n_features))
        dummy[:, -1] = predictions
        predictions_actual = self.scaler.inverse_transform(dummy)[:, -1]
        
        return predictions_actual
    
    def inverse_transform(self, scaled_values):
        """
        Inverse transform scaled values back to original scale
        
        Args:
            scaled_values: Scaled values to transform
            
        Returns:
            Original scale values
        """
        # Reshape if needed
        if len(scaled_values.shape) == 1:
            scaled_values = scaled_values.reshape(-1, 1)
        
        # Get number of features from scaler
        try:
            if hasattr(self.scaler, 'n_features_in_'):
                n_features = self.scaler.n_features_in_
            elif hasattr(self.scaler, 'feature_names_in_'):
                n_features = len(self.scaler.feature_names_in_)
            else:
                n_features = scaled_values.shape[1] if len(scaled_values.shape) > 1 else 1
        except:
            n_features = 1
        
        # Create dummy array for inverse transform
        dummy = np.zeros((len(scaled_values), n_features))
        dummy[:, -1] = scaled_values.flatten()
        
        return self.scaler.inverse_transform(dummy)[:, -1]
