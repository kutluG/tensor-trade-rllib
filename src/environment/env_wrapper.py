"""
TensorTrade Environment Wrapper for Ray RLlib

This module provides a wrapper around TensorTrade environments to make them
compatible with Ray RLlib's requirements.
"""

import numpy as np
import gym
from gym import spaces
from typing import Dict, Any, Tuple, Optional
import tensortrade.env.default as default
from tensortrade.env.generic import ActionScheme, RewardScheme, Renderer
from tensortrade.feed.core import Stream, DataFeed
from tensortrade.oms.exchanges import Exchange
from tensortrade.oms.services.execution.simulated import execute_order
from tensortrade.oms.instruments import USD, BTC, ETH, Instrument
from tensortrade.oms.wallets import Wallet, Portfolio
from tensortrade.oms.orders import (
    Order,
    proportion_order,
    TradeSide,
    TradeType
)


class TensorTradeEnv(gym.Env):
    """
    A Gym-compatible environment wrapper for TensorTrade.
    
    This wrapper ensures compatibility with Ray RLlib by:
    - Properly defining observation and action spaces
    - Implementing required Gym interface methods
    - Handling episode termination correctly
    - Supporting both training and evaluation modes
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the TensorTrade environment.
        
        Args:
            config: Configuration dictionary containing:
                - exchange: Exchange instance
                - action_scheme: ActionScheme instance
                - reward_scheme: RewardScheme instance
                - feed: DataFeed instance
                - renderer_feed: Optional renderer feed
                - window_size: Observation window size
                - max_allowed_loss: Maximum drawdown before episode termination
        """
        super().__init__()
        
        self.exchange = config.get('exchange')
        self.action_scheme = config.get('action_scheme')
        self.reward_scheme = config.get('reward_scheme')
        self.feed = config.get('feed')
        self.renderer_feed = config.get('renderer_feed', None)
        self.window_size = config.get('window_size', 10)
        self.max_allowed_loss = config.get('max_allowed_loss', 0.5)
        
        # Portfolio tracking
        self.portfolio = config.get('portfolio')
        
        # Episode tracking
        self.episode_steps = 0
        self.max_episode_steps = config.get('max_episode_steps', 1000)
        
        # Define observation space
        # Observation includes: [price features, portfolio state, position info]
        obs_shape = self._calculate_observation_shape()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_shape,),
            dtype=np.float32
        )
        
        # Define action space based on action scheme
        if hasattr(self.action_scheme, 'action_space'):
            self.action_space = self.action_scheme.action_space
        else:
            # Default to discrete actions: hold, buy, sell
            self.action_space = spaces.Discrete(3)
        
        # Initialize state
        self._current_step = 0
        self._done = False
        self._info = {}
        
    def _calculate_observation_shape(self) -> int:
        """Calculate the shape of the observation space."""
        # This should be customized based on your feature engineering
        # Default: window_size * num_features + portfolio_state
        num_price_features = 5  # OHLCV
        num_portfolio_features = 4  # cash, asset_value, total_value, position
        return self.window_size * num_price_features + num_portfolio_features
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional reset options
            
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        super().reset(seed=seed)
        
        # Reset the feed
        self.feed.reset()
        
        # Reset portfolio
        if self.portfolio:
            self.portfolio.reset()
        
        # Reset tracking variables
        self.episode_steps = 0
        self._current_step = 0
        self._done = False
        self._info = {
            'episode_reward': 0.0,
            'total_trades': 0,
            'total_pnl': 0.0,
            'max_drawdown': 0.0
        }
        
        # Get initial observation
        observation = self._get_observation()
        
        return observation, self._info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            observation: Next observation
            reward: Reward received
            terminated: Whether episode ended naturally
            truncated: Whether episode was truncated
            info: Additional information
        """
        # Execute action through action scheme
        orders = self.action_scheme.get_orders(action, self.portfolio)
        
        # Execute orders on exchange
        for order in orders:
            if order:
                self.exchange.execute_order(order)
        
        # Update portfolio
        self.portfolio.step()
        
        # Get reward
        reward = self.reward_scheme.get_reward(self.portfolio)
        
        # Update tracking
        self.episode_steps += 1
        self._current_step += 1
        self._info['episode_reward'] += reward
        self._info['total_trades'] += len(orders)
        
        # Get next observation
        observation = self._get_observation()
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.episode_steps >= self.max_episode_steps
        
        # Update info
        self._update_info()
        
        return observation, reward, terminated, truncated, self._info
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation from the environment.
        
        Returns:
            Observation array
        """
        # Get price data from feed
        price_data = self.feed.next()
        
        # Get portfolio state
        portfolio_state = self._get_portfolio_state()
        
        # Combine into observation vector
        observation = np.concatenate([
            price_data.flatten(),
            portfolio_state
        ]).astype(np.float32)
        
        return observation
    
    def _get_portfolio_state(self) -> np.ndarray:
        """
        Get current portfolio state.
        
        Returns:
            Portfolio state array [cash, asset_value, total_value, position]
        """
        if self.portfolio:
            cash = self.portfolio.cash
            asset_value = sum(wallet.balance.size for wallet in self.portfolio.wallets[1:])
            total_value = cash + asset_value
            position = asset_value / total_value if total_value > 0 else 0.0
            
            return np.array([cash, asset_value, total_value, position], dtype=np.float32)
        else:
            return np.zeros(4, dtype=np.float32)
    
    def _check_termination(self) -> bool:
        """
        Check if episode should terminate.
        
        Returns:
            True if episode should end, False otherwise
        """
        # Check if portfolio value dropped too much
        if self.portfolio:
            initial_value = self.portfolio.initial_value
            current_value = self.portfolio.total_value
            loss = (initial_value - current_value) / initial_value
            
            if loss > self.max_allowed_loss:
                self._info['termination_reason'] = 'max_loss_exceeded'
                return True
        
        # Check if data feed is exhausted
        if not self.feed.has_next():
            self._info['termination_reason'] = 'data_exhausted'
            return True
        
        return False
    
    def _update_info(self):
        """Update info dictionary with current statistics."""
        if self.portfolio:
            self._info['total_pnl'] = self.portfolio.profit_loss
            self._info['total_value'] = self.portfolio.total_value
            
            # Calculate max drawdown
            # This is a simplified calculation
            if hasattr(self.portfolio, 'performance'):
                self._info['max_drawdown'] = self.portfolio.performance.max_drawdown()
    
    def render(self, mode='human'):
        """Render the environment (optional)."""
        if mode == 'human':
            print(f"Step: {self.episode_steps}")
            print(f"Portfolio Value: {self.portfolio.total_value if self.portfolio else 'N/A'}")
            print(f"Episode Reward: {self._info['episode_reward']}")
    
    def close(self):
        """Clean up resources."""
        pass


class SimpleTradingEnv(TensorTradeEnv):
    """
    A simplified trading environment with basic buy/sell/hold actions.
    
    This environment is easier to configure and suitable for getting started.
    """
    
    def __init__(self, 
                 df,
                 initial_balance: float = 10000.0,
                 commission: float = 0.001,
                 window_size: int = 10,
                 max_episode_steps: int = 1000):
        """
        Initialize simple trading environment.
        
        Args:
            df: DataFrame with OHLCV data
            initial_balance: Starting cash balance
            commission: Trading commission (0.001 = 0.1%)
            window_size: Observation window size
            max_episode_steps: Maximum steps per episode
        """
        # This is a simplified initialization
        # In practice, you'll need to properly set up TensorTrade components
        
        config = {
            'window_size': window_size,
            'max_episode_steps': max_episode_steps,
            'max_allowed_loss': 0.5,
        }
        
        # Note: Full implementation requires proper TensorTrade setup
        # This is a template structure
        super().__init__(config)


def create_tensortrade_env(config: Dict[str, Any]) -> TensorTradeEnv:
    """
    Factory function to create TensorTrade environment.
    
    Args:
        config: Environment configuration
        
    Returns:
        Configured TensorTradeEnv instance
    """
    # Extract configuration
    data = config.get('data')
    initial_balance = config.get('initial_balance', 10000.0)
    commission = config.get('commission', 0.001)
    window_size = config.get('window_size', 10)
    
    # Set up TensorTrade components
    # (This is a template - actual implementation depends on your needs)
    
    # Create exchange
    exchange = Exchange("binance", service=execute_order)(
        Stream.source(data['close'].tolist(), dtype="float").rename("USD-BTC")
    )
    
    # Create portfolio
    portfolio = Portfolio(USD, [
        Wallet(exchange, initial_balance * USD),
        Wallet(exchange, 0 * BTC)
    ])
    
    # Create action scheme (simple discrete actions)
    from tensortrade.env.default.actions import SimpleOrders
    action_scheme = SimpleOrders()
    
    # Create reward scheme
    from tensortrade.env.default.rewards import SimpleProfit
    reward_scheme = SimpleProfit()
    
    # Create data feed
    feed = DataFeed([
        Stream.source(data['open'].tolist(), dtype="float").rename("open"),
        Stream.source(data['high'].tolist(), dtype="float").rename("high"),
        Stream.source(data['low'].tolist(), dtype="float").rename("low"),
        Stream.source(data['close'].tolist(), dtype="float").rename("close"),
        Stream.source(data['volume'].tolist(), dtype="float").rename("volume"),
    ])
    
    # Create environment
    env_config = {
        'exchange': exchange,
        'action_scheme': action_scheme,
        'reward_scheme': reward_scheme,
        'feed': feed,
        'portfolio': portfolio,
        'window_size': window_size,
        'max_episode_steps': len(data) - window_size,
    }
    
    return TensorTradeEnv(env_config)
