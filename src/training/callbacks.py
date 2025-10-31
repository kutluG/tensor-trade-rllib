"""
Custom callbacks for training monitoring and logging.
"""

from typing import Dict, Optional
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.env import BaseEnv
from ray.rllib.evaluation import Episode, RolloutWorker
from ray.rllib.policy import Policy
from ray.rllib.policy.sample_batch import SampleBatch


class TradingCallbacks(DefaultCallbacks):
    """
    Custom callbacks for monitoring trading agent training.
    
    Tracks additional metrics specific to trading:
    - Portfolio value
    - Total trades
    - Win rate
    - Sharpe ratio
    - Max drawdown
    """
    
    def on_episode_start(self,
                        *,
                        worker: RolloutWorker,
                        base_env: BaseEnv,
                        policies: Dict[str, Policy],
                        episode: Episode,
                        env_index: int,
                        **kwargs) -> None:
        """
        Called at the start of each episode.
        
        Initialize episode-level tracking variables.
        """
        # Initialize custom metrics
        episode.user_data['portfolio_values'] = []
        episode.user_data['trades'] = []
        episode.user_data['returns'] = []
    
    def on_episode_step(self,
                       *,
                       worker: RolloutWorker,
                       base_env: BaseEnv,
                       policies: Optional[Dict[str, Policy]] = None,
                       episode: Episode,
                       env_index: int,
                       **kwargs) -> None:
        """
        Called after each environment step.
        
        Track portfolio value and trading activity.
        """
        # Get environment info
        info = episode.last_info_for()
        
        if info:
            # Track portfolio value
            if 'total_value' in info:
                episode.user_data['portfolio_values'].append(info['total_value'])
            
            # Track trades
            if 'total_trades' in info:
                current_trades = info['total_trades']
                if len(episode.user_data['trades']) > 0:
                    new_trades = current_trades - episode.user_data['trades'][-1]
                    if new_trades > 0:
                        episode.user_data['trades'].append(current_trades)
                else:
                    episode.user_data['trades'].append(current_trades)
    
    def on_episode_end(self,
                      *,
                      worker: RolloutWorker,
                      base_env: BaseEnv,
                      policies: Dict[str, Policy],
                      episode: Episode,
                      env_index: int,
                      **kwargs) -> None:
        """
        Called at the end of each episode.
        
        Calculate and log trading-specific metrics.
        """
        import numpy as np
        
        # Get final info
        info = episode.last_info_for()
        
        # Log total PnL
        if 'total_pnl' in info:
            episode.custom_metrics['total_pnl'] = info['total_pnl']
        
        # Log total trades
        if 'total_trades' in info:
            episode.custom_metrics['total_trades'] = info['total_trades']
        
        # Log max drawdown
        if 'max_drawdown' in info:
            episode.custom_metrics['max_drawdown'] = info['max_drawdown']
        
        # Calculate portfolio performance metrics
        portfolio_values = episode.user_data.get('portfolio_values', [])
        if len(portfolio_values) > 1:
            # Final portfolio value
            episode.custom_metrics['final_portfolio_value'] = portfolio_values[-1]
            
            # Total return
            initial_value = portfolio_values[0]
            final_value = portfolio_values[-1]
            total_return = (final_value - initial_value) / initial_value
            episode.custom_metrics['total_return'] = total_return
            
            # Calculate returns series
            returns = np.diff(portfolio_values) / portfolio_values[:-1]
            
            # Sharpe ratio (assuming 252 trading days per year)
            if len(returns) > 0 and np.std(returns) > 0:
                sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)
                episode.custom_metrics['sharpe_ratio'] = sharpe_ratio
            
            # Max drawdown from portfolio values
            cummax = np.maximum.accumulate(portfolio_values)
            drawdowns = (cummax - portfolio_values) / cummax
            max_dd = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
            episode.custom_metrics['calculated_max_drawdown'] = max_dd
            
            # Win rate (if we track individual trades)
            trades = episode.user_data.get('trades', [])
            if len(trades) > 0:
                episode.custom_metrics['total_trades_count'] = len(trades)


class PerformanceMonitor(DefaultCallbacks):
    """
    Simplified performance monitoring callback.
    
    Logs key performance indicators for easy tracking.
    """
    
    def on_train_result(self, *, algorithm, result: Dict, **kwargs) -> None:
        """
        Called after each training iteration.
        
        Log important training metrics.
        """
        # Extract key metrics
        metrics = {
            'episode_reward_mean': result.get('episode_reward_mean', 0),
            'episode_reward_max': result.get('episode_reward_max', 0),
            'episode_reward_min': result.get('episode_reward_min', 0),
            'episode_len_mean': result.get('episode_len_mean', 0),
            'episodes_this_iter': result.get('episodes_this_iter', 0),
        }
        
        # Log custom metrics if available
        if 'custom_metrics' in result:
            custom = result['custom_metrics']
            if 'total_pnl_mean' in custom:
                metrics['total_pnl_mean'] = custom['total_pnl_mean']
            if 'sharpe_ratio_mean' in custom:
                metrics['sharpe_ratio_mean'] = custom['sharpe_ratio_mean']
            if 'max_drawdown_mean' in custom:
                metrics['max_drawdown_mean'] = custom['max_drawdown_mean']
        
        # Print progress
        print(f"\nIteration {result.get('training_iteration', 0)}:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
