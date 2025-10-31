"""
Visualization utilities for trading performance.

This module provides functions to visualize agent performance, portfolio evolution,
and trading behavior.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional, Dict, Any
import seaborn as sns

# Set style
sns.set_style('darkgrid')
plt.rcParams['figure.figsize'] = (14, 8)


def plot_portfolio_evolution(portfolio_values: List[float],
                            dates: Optional[List] = None,
                            benchmark: Optional[List[float]] = None,
                            save_path: Optional[str] = None):
    """
    Plot portfolio value evolution over time.
    
    Args:
        portfolio_values: List of portfolio values
        dates: Optional list of dates
        benchmark: Optional benchmark values to compare against
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x_axis = dates if dates is not None else range(len(portfolio_values))
    
    # Plot portfolio value
    ax.plot(x_axis, portfolio_values, label='Portfolio Value', linewidth=2, color='blue')
    
    # Plot benchmark if provided
    if benchmark is not None:
        ax.plot(x_axis, benchmark, label='Benchmark (Buy & Hold)', 
               linewidth=2, linestyle='--', color='gray', alpha=0.7)
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax.set_title('Portfolio Value Evolution', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_returns_distribution(returns: np.ndarray,
                              save_path: Optional[str] = None):
    """
    Plot distribution of returns.
    
    Args:
        returns: Array of returns
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(returns, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0].axvline(returns.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {returns.mean():.4f}')
    axes[0].set_xlabel('Returns', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Returns Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(returns, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (Normal Distribution)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_drawdown(portfolio_values: List[float],
                 dates: Optional[List] = None,
                 save_path: Optional[str] = None):
    """
    Plot drawdown over time.
    
    Args:
        portfolio_values: List of portfolio values
        dates: Optional list of dates
        save_path: Path to save figure
    """
    # Calculate drawdown
    cummax = np.maximum.accumulate(portfolio_values)
    drawdown = (cummax - portfolio_values) / cummax * 100  # As percentage
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x_axis = dates if dates is not None else range(len(drawdown))
    
    ax.fill_between(x_axis, 0, drawdown, alpha=0.3, color='red')
    ax.plot(x_axis, drawdown, color='darkred', linewidth=2)
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Drawdown (%)', fontsize=12)
    ax.set_title('Portfolio Drawdown', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add max drawdown annotation
    max_dd_idx = np.argmax(drawdown)
    max_dd = drawdown[max_dd_idx]
    ax.annotate(f'Max Drawdown: {max_dd:.2f}%',
               xy=(x_axis[max_dd_idx] if dates else max_dd_idx, max_dd),
               xytext=(10, 10), textcoords='offset points',
               bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
               arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_training_progress(results_df: pd.DataFrame,
                          metrics: List[str] = ['episode_reward_mean'],
                          save_path: Optional[str] = None):
    """
    Plot training progress metrics.
    
    Args:
        results_df: DataFrame with training results
        metrics: List of metrics to plot
        save_path: Path to save figure
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(14, 5*n_metrics))
    
    if n_metrics == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        if metric in results_df.columns:
            axes[i].plot(results_df['training_iteration'], results_df[metric], 
                        linewidth=2, marker='o', markersize=3)
            axes[i].set_xlabel('Training Iteration', fontsize=12)
            axes[i].set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
            axes[i].set_title(f'{metric.replace("_", " ").title()} Over Time', 
                            fontsize=14, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_hyperparameter_comparison(results_df: pd.DataFrame,
                                   param_name: str,
                                   metric: str = 'episode_reward_mean',
                                   save_path: Optional[str] = None):
    """
    Compare performance across different hyperparameter values.
    
    Args:
        results_df: DataFrame with tuning results
        param_name: Hyperparameter to compare
        metric: Performance metric to plot
        save_path: Path to save figure
    """
    if param_name not in results_df.columns:
        print(f"Parameter '{param_name}' not found in results")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Group by parameter value
    grouped = results_df.groupby(param_name)[metric].agg(['mean', 'std', 'count'])
    
    # Plot
    x_pos = np.arange(len(grouped))
    ax.bar(x_pos, grouped['mean'], yerr=grouped['std'], 
          alpha=0.7, capsize=5, color='steelblue', edgecolor='black')
    
    ax.set_xlabel(param_name.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f'{metric.replace("_", " ").title()} vs {param_name.replace("_", " ").title()}',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(grouped.index, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_actions_distribution(actions: List[int],
                              action_names: Optional[Dict[int, str]] = None,
                              save_path: Optional[str] = None):
    """
    Plot distribution of actions taken by agent.
    
    Args:
        actions: List of actions taken
        action_names: Optional mapping of action indices to names
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    unique_actions, counts = np.unique(actions, return_counts=True)
    
    if action_names:
        labels = [action_names.get(a, f'Action {a}') for a in unique_actions]
    else:
        labels = [f'Action {a}' for a in unique_actions]
    
    ax.bar(labels, counts, alpha=0.7, color='teal', edgecolor='black')
    ax.set_xlabel('Action', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Action Distribution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    total = len(actions)
    for i, (label, count) in enumerate(zip(labels, counts)):
        percentage = (count / total) * 100
        ax.text(i, count, f'{percentage:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def create_performance_report(results: Dict[str, Any],
                             portfolio_values: List[float],
                             returns: np.ndarray,
                             actions: Optional[List[int]] = None,
                             output_dir: str = 'results/visualizations'):
    """
    Create a comprehensive performance report with multiple visualizations.
    
    Args:
        results: Dictionary of performance metrics
        portfolio_values: List of portfolio values over time
        returns: Array of returns
        actions: Optional list of actions taken
        output_dir: Directory to save visualizations
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Generating performance report...")
    
    # 1. Portfolio evolution
    plot_portfolio_evolution(
        portfolio_values,
        save_path=str(output_path / 'portfolio_evolution.png')
    )
    
    # 2. Returns distribution
    plot_returns_distribution(
        returns,
        save_path=str(output_path / 'returns_distribution.png')
    )
    
    # 3. Drawdown
    plot_drawdown(
        portfolio_values,
        save_path=str(output_path / 'drawdown.png')
    )
    
    # 4. Actions distribution (if provided)
    if actions is not None:
        action_names = {0: 'Hold', 1: 'Buy', 2: 'Sell'}  # Adjust based on your action scheme
        plot_actions_distribution(
            actions,
            action_names=action_names,
            save_path=str(output_path / 'actions_distribution.png')
        )
    
    print(f"\nPerformance report generated in: {output_path}")
    print("\nGenerated visualizations:")
    print("  - portfolio_evolution.png")
    print("  - returns_distribution.png")
    print("  - drawdown.png")
    if actions is not None:
        print("  - actions_distribution.png")


if __name__ == '__main__':
    # Example usage with dummy data
    print("Generating example visualizations...")
    
    # Generate sample data
    np.random.seed(42)
    n_steps = 250
    
    # Simulate portfolio values
    returns = np.random.normal(0.001, 0.02, n_steps)
    portfolio_values = 10000 * np.exp(np.cumsum(returns))
    
    # Simulate actions
    actions = np.random.choice([0, 1, 2], size=n_steps, p=[0.6, 0.2, 0.2])
    
    # Create performance report
    results = {
        'total_return': (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0],
        'sharpe_ratio': np.mean(returns) / np.std(returns) * np.sqrt(252),
    }
    
    create_performance_report(
        results=results,
        portfolio_values=portfolio_values.tolist(),
        returns=returns,
        actions=actions.tolist(),
        output_dir='results/example_visualizations'
    )
    
    print("\nExample visualizations created!")
