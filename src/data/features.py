"""
Feature engineering for trading data.

This module provides technical indicators and feature transformations.
"""

import pandas as pd
import numpy as np
from typing import List, Optional


class FeatureEngine:
    """
    Feature engineering for trading data.
    
    Adds technical indicators and derived features to improve agent performance.
    """
    
    def __init__(self):
        """Initialize feature engine."""
        pass
    
    def add_returns(self, df: pd.DataFrame, periods: List[int] = [1, 5, 10]) -> pd.DataFrame:
        """
        Add return features for multiple periods.
        
        Args:
            df: Input DataFrame with Close prices
            periods: List of periods to calculate returns for
            
        Returns:
            DataFrame with return features added
        """
        df = df.copy()
        
        for period in periods:
            df[f'return_{period}'] = df['Close'].pct_change(period)
        
        return df
    
    def add_moving_averages(self, df: pd.DataFrame, windows: List[int] = [5, 10, 20, 50]) -> pd.DataFrame:
        """
        Add simple and exponential moving averages.
        
        Args:
            df: Input DataFrame with Close prices
            windows: List of window sizes
            
        Returns:
            DataFrame with MA features added
        """
        df = df.copy()
        
        for window in windows:
            # Simple Moving Average
            df[f'sma_{window}'] = df['Close'].rolling(window=window).mean()
            
            # Exponential Moving Average
            df[f'ema_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
            
            # Price relative to MA
            df[f'close_sma_{window}_ratio'] = df['Close'] / df[f'sma_{window}']
        
        return df
    
    def add_volatility(self, df: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Add volatility features.
        
        Args:
            df: Input DataFrame with Close prices
            windows: List of window sizes
            
        Returns:
            DataFrame with volatility features added
        """
        df = df.copy()
        
        # Calculate returns first
        returns = df['Close'].pct_change()
        
        for window in windows:
            # Historical volatility (standard deviation of returns)
            df[f'volatility_{window}'] = returns.rolling(window=window).std()
            
            # Parkinson's volatility (uses high-low range)
            df[f'parkinson_vol_{window}'] = np.sqrt(
                (1 / (4 * np.log(2))) * 
                ((np.log(df['High'] / df['Low']) ** 2).rolling(window=window).mean())
            )
        
        return df
    
    def add_momentum(self, df: pd.DataFrame, periods: List[int] = [10, 20]) -> pd.DataFrame:
        """
        Add momentum indicators.
        
        Args:
            df: Input DataFrame
            periods: List of periods for momentum calculation
            
        Returns:
            DataFrame with momentum features added
        """
        df = df.copy()
        
        for period in periods:
            # Rate of Change (ROC)
            df[f'roc_{period}'] = ((df['Close'] - df['Close'].shift(period)) / 
                                   df['Close'].shift(period)) * 100
            
            # Momentum
            df[f'momentum_{period}'] = df['Close'] - df['Close'].shift(period)
        
        return df
    
    def add_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Add Relative Strength Index (RSI).
        
        Args:
            df: Input DataFrame with Close prices
            period: RSI period (default: 14)
            
        Returns:
            DataFrame with RSI added
        """
        df = df.copy()
        
        # Calculate price changes
        delta = df['Close'].diff()
        
        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = -delta.where(delta < 0, 0)
        
        # Calculate average gains and losses
        avg_gains = gains.rolling(window=period).mean()
        avg_losses = losses.rolling(window=period).mean()
        
        # Calculate RS and RSI
        rs = avg_gains / avg_losses
        df['rsi'] = 100 - (100 / (1 + rs))
        
        return df
    
    def add_macd(self, df: pd.DataFrame, 
                 fast: int = 12, 
                 slow: int = 26, 
                 signal: int = 9) -> pd.DataFrame:
        """
        Add MACD (Moving Average Convergence Divergence).
        
        Args:
            df: Input DataFrame with Close prices
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            DataFrame with MACD features added
        """
        df = df.copy()
        
        # Calculate MACD line
        ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        
        # Calculate signal line
        df['macd_signal'] = df['macd'].ewm(span=signal, adjust=False).mean()
        
        # Calculate MACD histogram
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        return df
    
    def add_bollinger_bands(self, df: pd.DataFrame, 
                           window: int = 20, 
                           num_std: float = 2.0) -> pd.DataFrame:
        """
        Add Bollinger Bands.
        
        Args:
            df: Input DataFrame with Close prices
            window: Moving average window
            num_std: Number of standard deviations
            
        Returns:
            DataFrame with Bollinger Bands added
        """
        df = df.copy()
        
        # Calculate middle band (SMA)
        df['bb_middle'] = df['Close'].rolling(window=window).mean()
        
        # Calculate standard deviation
        rolling_std = df['Close'].rolling(window=window).std()
        
        # Calculate upper and lower bands
        df['bb_upper'] = df['bb_middle'] + (rolling_std * num_std)
        df['bb_lower'] = df['bb_middle'] - (rolling_std * num_std)
        
        # Calculate bandwidth and %B
        df['bb_bandwidth'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_percent'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        return df
    
    def add_volume_features(self, df: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Add volume-based features.
        
        Args:
            df: Input DataFrame with Volume
            windows: List of window sizes
            
        Returns:
            DataFrame with volume features added
        """
        df = df.copy()
        
        for window in windows:
            # Volume moving average
            df[f'volume_ma_{window}'] = df['Volume'].rolling(window=window).mean()
            
            # Volume ratio (current volume / average volume)
            df[f'volume_ratio_{window}'] = df['Volume'] / df[f'volume_ma_{window}']
        
        # On-Balance Volume (OBV)
        df['obv'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        
        return df
    
    def add_price_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price pattern features.
        
        Args:
            df: Input DataFrame with OHLC
            
        Returns:
            DataFrame with pattern features added
        """
        df = df.copy()
        
        # Body size (close - open)
        df['body'] = df['Close'] - df['Open']
        df['body_pct'] = df['body'] / df['Open']
        
        # Wick sizes
        df['upper_wick'] = df['High'] - df[['Open', 'Close']].max(axis=1)
        df['lower_wick'] = df[['Open', 'Close']].min(axis=1) - df['Low']
        
        # Range (high - low)
        df['range'] = df['High'] - df['Low']
        df['range_pct'] = df['range'] / df['Open']
        
        # Gap detection
        df['gap'] = df['Open'] - df['Close'].shift(1)
        df['gap_pct'] = df['gap'] / df['Close'].shift(1)
        
        return df
    
    def add_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all available features.
        
        Args:
            df: Input DataFrame with OHLCV
            
        Returns:
            DataFrame with all features added
        """
        df = df.copy()
        
        print("Adding features...")
        df = self.add_returns(df)
        df = self.add_moving_averages(df)
        df = self.add_volatility(df)
        df = self.add_momentum(df)
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_bollinger_bands(df)
        df = self.add_volume_features(df)
        df = self.add_price_patterns(df)
        
        # Drop NaN values created by rolling windows
        initial_len = len(df)
        df.dropna(inplace=True)
        dropped = initial_len - len(df)
        
        print(f"Features added. Dropped {dropped} rows with NaN values.")
        print(f"Final feature count: {len(df.columns)} columns")
        
        return df
    
    def select_features(self, df: pd.DataFrame, feature_list: List[str]) -> pd.DataFrame:
        """
        Select specific features from DataFrame.
        
        Args:
            df: Input DataFrame
            feature_list: List of feature names to keep
            
        Returns:
            DataFrame with selected features only
        """
        available_features = [f for f in feature_list if f in df.columns]
        missing_features = set(feature_list) - set(available_features)
        
        if missing_features:
            print(f"Warning: Missing features: {missing_features}")
        
        return df[available_features].copy()


if __name__ == '__main__':
    # Example usage
    from .data_loader import DataLoader
    
    print("Loading data...")
    loader = DataLoader('data/sample_data.csv')
    df = loader.load_data()
    
    print("\nAdding features...")
    feature_engine = FeatureEngine()
    df_with_features = feature_engine.add_all_features(df)
    
    print("\nFeatures added:")
    print(df_with_features.columns.tolist())
    print(f"\nDataFrame shape: {df_with_features.shape}")
    print("\nFirst few rows:")
    print(df_with_features.head())
