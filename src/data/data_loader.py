"""
Data loading and preprocessing utilities for trading agents.

This module handles loading market data, feature engineering, and train/test splitting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List, Dict
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """
    Handles loading and preprocessing of market data.
    """
    
    def __init__(self, 
                 data_path: str,
                 date_column: str = 'Date',
                 required_columns: Optional[List[str]] = None):
        """
        Initialize data loader.
        
        Args:
            data_path: Path to CSV file or directory
            date_column: Name of date/timestamp column
            required_columns: List of required columns (default: OHLCV)
        """
        self.data_path = Path(data_path)
        self.date_column = date_column
        self.required_columns = required_columns or ['Open', 'High', 'Low', 'Close', 'Volume']
        
    def load_data(self) -> pd.DataFrame:
        """
        Load market data from CSV file.
        
        Returns:
            DataFrame with market data
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        # Load CSV
        df = pd.read_csv(self.data_path)
        
        # Parse dates
        if self.date_column in df.columns:
            df[self.date_column] = pd.to_datetime(df[self.date_column])
            df.set_index(self.date_column, inplace=True)
        
        # Validate required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Sort by date
        df.sort_index(inplace=True)
        
        # Remove any NaN values
        df.dropna(inplace=True)
        
        return df
    
    def split_train_test(self, 
                         df: pd.DataFrame,
                         train_ratio: float = 0.8,
                         shuffle: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and testing sets.
        
        Args:
            df: Input DataFrame
            train_ratio: Ratio of training data (0.0-1.0)
            shuffle: Whether to shuffle data (not recommended for time series)
            
        Returns:
            Tuple of (train_df, test_df)
        """
        if shuffle:
            df = df.sample(frac=1.0, random_state=42)
        
        split_idx = int(len(df) * train_ratio)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        print(f"Training set: {len(train_df)} samples")
        print(f"Testing set: {len(test_df)} samples")
        print(f"Train date range: {train_df.index[0]} to {train_df.index[-1]}")
        print(f"Test date range: {test_df.index[0]} to {test_df.index[-1]}")
        
        return train_df, test_df
    
    def normalize_data(self, 
                       df: pd.DataFrame,
                       method: str = 'minmax',
                       columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Normalize data for better training stability.
        
        Args:
            df: Input DataFrame
            method: Normalization method ('minmax', 'standard', or 'log')
            columns: Columns to normalize (default: all numeric columns)
            
        Returns:
            Normalized DataFrame
        """
        df = df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if method == 'minmax':
            for col in columns:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val > min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
        
        elif method == 'standard':
            for col in columns:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val > 0:
                    df[col] = (df[col] - mean_val) / std_val
        
        elif method == 'log':
            for col in columns:
                if (df[col] > 0).all():
                    df[col] = np.log(df[col])
                else:
                    print(f"Warning: Skipping log transform for {col} (contains non-positive values)")
        
        return df


def create_sample_data(output_path: str, 
                      num_days: int = 365,
                      initial_price: float = 100.0,
                      volatility: float = 0.02) -> pd.DataFrame:
    """
    Create sample market data for testing.
    
    Args:
        output_path: Path to save CSV file
        num_days: Number of days to generate
        initial_price: Starting price
        volatility: Daily volatility
        
    Returns:
        DataFrame with sample data
    """
    np.random.seed(42)
    
    # Generate dates
    dates = pd.date_range(start='2020-01-01', periods=num_days, freq='D')
    
    # Generate random walk prices
    returns = np.random.normal(0.001, volatility, num_days)
    prices = initial_price * np.exp(np.cumsum(returns))
    
    # Generate OHLCV data
    data = {
        'Date': dates,
        'Open': prices * (1 + np.random.uniform(-0.01, 0.01, num_days)),
        'High': prices * (1 + np.random.uniform(0.0, 0.02, num_days)),
        'Low': prices * (1 + np.random.uniform(-0.02, 0.0, num_days)),
        'Close': prices,
        'Volume': np.random.uniform(1000000, 10000000, num_days)
    }
    
    df = pd.DataFrame(data)
    
    # Ensure High is highest and Low is lowest
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
    
    # Save to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Sample data created: {output_path}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Price range: ${df['Close'].min():.2f} to ${df['Close'].max():.2f}")
    
    return df


def load_and_prepare_data(data_path: str,
                          train_ratio: float = 0.8,
                          normalize: bool = True,
                          add_features: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete data loading and preparation pipeline.
    
    Args:
        data_path: Path to data file
        train_ratio: Train/test split ratio
        normalize: Whether to normalize data
        add_features: Whether to add technical indicators
        
    Returns:
        Tuple of (train_df, test_df)
    """
    # Load data
    loader = DataLoader(data_path)
    df = loader.load_data()
    
    # Add features if requested
    if add_features:
        from .features import FeatureEngine
        feature_engine = FeatureEngine()
        df = feature_engine.add_all_features(df)
    
    # Split train/test
    train_df, test_df = loader.split_train_test(df, train_ratio=train_ratio)
    
    # Normalize if requested
    if normalize:
        # Fit normalization on training data only
        train_df = loader.normalize_data(train_df, method='standard')
        test_df = loader.normalize_data(test_df, method='standard')
    
    return train_df, test_df


if __name__ == '__main__':
    # Example usage: Create sample data
    print("Creating sample market data...")
    df = create_sample_data(
        output_path='data/sample_data.csv',
        num_days=1000,
        initial_price=100.0,
        volatility=0.02
    )
    
    print("\nLoading and preparing data...")
    train_df, test_df = load_and_prepare_data(
        data_path='data/sample_data.csv',
        train_ratio=0.8,
        normalize=False,
        add_features=False
    )
    
    print("\nData preparation complete!")
