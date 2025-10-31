"""
Custom reward schemes for trading agents.

This module provides various reward functions to train RL agents with different objectives.
"""

import numpy as np
from typing import Optional
from tensortrade.env.generic import RewardScheme
from tensortrade.oms.orders import Order, TradeSide


class RiskAdjustedReturns(RewardScheme):
    """
    Risk-adjusted reward scheme using Sharpe ratio.
    
    Rewards the agent based on risk-adjusted returns rather than raw profits.
    This encourages the agent to consider volatility and risk management.
    """
    
    def __init__(self, return_algorithm: str = 'sharpe', risk_free_rate: float = 0.0, window_size: int = 10):
        """
        Initialize risk-adjusted reward scheme.
        
        Args:
            return_algorithm: Algorithm to use ('sharpe', 'sortino', or 'calmar')
            risk_free_rate: Risk-free rate for Sharpe/Sortino calculation
            window_size: Window for calculating volatility
        """
        super().__init__()
        self.return_algorithm = return_algorithm
        self.risk_free_rate = risk_free_rate
        self.window_size = window_size
        self.returns_history = []
        
    def reward(self, env) -> float:
        """
        Calculate risk-adjusted reward.
        
        Args:
            env: Trading environment
            
        Returns:
            Risk-adjusted reward value
        """
        # Get portfolio value change
        portfolio = env.portfolio
        net_worth = portfolio.total_value
        
        if not hasattr(self, '_last_net_worth'):
            self._last_net_worth = portfolio.initial_value
            return 0.0
        
        # Calculate return
        returns = (net_worth - self._last_net_worth) / self._last_net_worth
        self._last_net_worth = net_worth
        
        # Store return in history
        self.returns_history.append(returns)
        if len(self.returns_history) > self.window_size:
            self.returns_history.pop(0)
        
        # Calculate risk-adjusted metric
        if len(self.returns_history) < 2:
            return returns
        
        returns_array = np.array(self.returns_history)
        mean_return = np.mean(returns_array)
        
        if self.return_algorithm == 'sharpe':
            std_return = np.std(returns_array)
            if std_return == 0:
                return 0.0
            sharpe = (mean_return - self.risk_free_rate) / std_return
            return sharpe
        
        elif self.return_algorithm == 'sortino':
            # Sortino ratio uses downside deviation
            downside_returns = returns_array[returns_array < 0]
            if len(downside_returns) == 0:
                return mean_return
            downside_std = np.std(downside_returns)
            if downside_std == 0:
                return 0.0
            sortino = (mean_return - self.risk_free_rate) / downside_std
            return sortino
        
        elif self.return_algorithm == 'calmar':
            # Calmar ratio: return / max drawdown
            cumulative = np.cumprod(1 + returns_array)
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (running_max - cumulative) / running_max
            max_drawdown = np.max(drawdown)
            if max_drawdown == 0:
                return mean_return
            calmar = mean_return / max_drawdown
            return calmar
        
        return returns
    
    def reset(self):
        """Reset the reward scheme."""
        self.returns_history = []
        if hasattr(self, '_last_net_worth'):
            delattr(self, '_last_net_worth')


class ProfitWithPenalty(RewardScheme):
    """
    Simple profit-based reward with penalties for excessive trading and large drawdowns.
    
    This scheme encourages profitability while discouraging over-trading and risky behavior.
    """
    
    def __init__(self, 
                 trade_penalty: float = 0.001,
                 drawdown_penalty: float = 1.0,
                 max_drawdown_threshold: float = 0.1):
        """
        Initialize profit with penalty reward scheme.
        
        Args:
            trade_penalty: Penalty per trade (to discourage over-trading)
            drawdown_penalty: Multiplier for drawdown penalty
            max_drawdown_threshold: Drawdown threshold for penalty
        """
        super().__init__()
        self.trade_penalty = trade_penalty
        self.drawdown_penalty = drawdown_penalty
        self.max_drawdown_threshold = max_drawdown_threshold
        self._last_net_worth = None
        self._peak_net_worth = None
        
    def reward(self, env) -> float:
        """
        Calculate reward with penalties.
        
        Args:
            env: Trading environment
            
        Returns:
            Reward value
        """
        portfolio = env.portfolio
        net_worth = portfolio.total_value
        
        # Initialize tracking
        if self._last_net_worth is None:
            self._last_net_worth = portfolio.initial_value
            self._peak_net_worth = portfolio.initial_value
            return 0.0
        
        # Calculate profit/loss
        profit = net_worth - self._last_net_worth
        
        # Calculate drawdown
        self._peak_net_worth = max(self._peak_net_worth, net_worth)
        drawdown = (self._peak_net_worth - net_worth) / self._peak_net_worth
        
        # Apply drawdown penalty if exceeds threshold
        drawdown_penalty = 0.0
        if drawdown > self.max_drawdown_threshold:
            drawdown_penalty = self.drawdown_penalty * (drawdown - self.max_drawdown_threshold)
        
        # Count trades executed
        num_trades = len(portfolio.order_history) if hasattr(portfolio, 'order_history') else 0
        trade_penalty = self.trade_penalty * num_trades
        
        # Calculate final reward
        reward = profit - trade_penalty - drawdown_penalty
        
        # Update last net worth
        self._last_net_worth = net_worth
        
        return reward
    
    def reset(self):
        """Reset the reward scheme."""
        self._last_net_worth = None
        self._peak_net_worth = None


class SimpleProfit(RewardScheme):
    """
    Simple profit-based reward scheme.
    
    Rewards the agent based on the change in portfolio value.
    """
    
    def __init__(self, window_size: int = 1):
        """
        Initialize simple profit reward scheme.
        
        Args:
            window_size: Number of steps to calculate profit over
        """
        super().__init__()
        self.window_size = window_size
        self._last_net_worth = None
        
    def reward(self, env) -> float:
        """
        Calculate simple profit reward.
        
        Args:
            env: Trading environment
            
        Returns:
            Profit/loss as reward
        """
        portfolio = env.portfolio
        net_worth = portfolio.total_value
        
        if self._last_net_worth is None:
            self._last_net_worth = portfolio.initial_value
            return 0.0
        
        # Calculate profit/loss
        profit = (net_worth - self._last_net_worth) / self._last_net_worth
        self._last_net_worth = net_worth
        
        return profit
    
    def reset(self):
        """Reset the reward scheme."""
        self._last_net_worth = None


class PositionBasedReturn(RewardScheme):
    """
    Position-based return (PBR) reward scheme.
    
    Rewards based on the return of the current position relative to entry price.
    """
    
    def __init__(self):
        super().__init__()
        self._position_entry_price = None
        self._position_size = 0
        
    def reward(self, env) -> float:
        """
        Calculate position-based return.
        
        Args:
            env: Trading environment
            
        Returns:
            Position-based return reward
        """
        portfolio = env.portfolio
        
        # Get current price
        current_price = env.exchange.quote_price(portfolio.base_instrument)
        
        # Check if we have a position
        if self._position_size == 0:
            # No position, no reward
            return 0.0
        
        # Calculate return from entry price
        if self._position_entry_price is None:
            return 0.0
        
        returns = (current_price - self._position_entry_price) / self._position_entry_price
        
        # Adjust by position size
        reward = returns * abs(self._position_size)
        
        return reward
    
    def reset(self):
        """Reset the reward scheme."""
        self._position_entry_price = None
        self._position_size = 0


def create_reward_scheme(scheme_type: str, **kwargs) -> RewardScheme:
    """
    Factory function to create reward schemes.
    
    Args:
        scheme_type: Type of reward scheme ('simple', 'risk_adjusted', 'penalty', 'pbr')
        **kwargs: Additional arguments for the reward scheme
        
    Returns:
        RewardScheme instance
    """
    if scheme_type == 'simple':
        return SimpleProfit(**kwargs)
    elif scheme_type == 'risk_adjusted':
        return RiskAdjustedReturns(**kwargs)
    elif scheme_type == 'penalty':
        return ProfitWithPenalty(**kwargs)
    elif scheme_type == 'pbr':
        return PositionBasedReturn(**kwargs)
    else:
        raise ValueError(f"Unknown reward scheme type: {scheme_type}")
