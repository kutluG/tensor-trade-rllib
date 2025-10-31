"""
Utility functions for the trading agent project.
"""

import json
import yaml
import pickle
from pathlib import Path
from typing import Any, Dict, Optional
import logging


def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None):
    """
    Set up logging configuration.
    
    Args:
        log_level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Optional file path to save logs
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
            config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {config_path.suffix}")
    
    return config


def save_config(config: Dict[str, Any], output_path: str):
    """
    Save configuration to YAML or JSON file.
    
    Args:
        config: Configuration dictionary
        output_path: Path to save configuration
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        if output_path.suffix == '.yaml' or output_path.suffix == '.yml':
            yaml.dump(config, f, default_flow_style=False)
        elif output_path.suffix == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported file format: {output_path.suffix}")


def save_model(model: Any, output_path: str):
    """
    Save model using pickle.
    
    Args:
        model: Model to save
        output_path: Path to save model
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)


def load_model(model_path: str) -> Any:
    """
    Load model from pickle file.
    
    Args:
        model_path: Path to model file
        
    Returns:
        Loaded model
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    return model


def ensure_dir(directory: str) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        directory: Directory path
        
    Returns:
        Path object
    """
    dir_path = Path(directory)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Get the latest checkpoint from a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        
    Returns:
        Path to latest checkpoint or None if not found
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    # Find all checkpoint directories
    checkpoints = [d for d in checkpoint_dir.iterdir() if d.is_dir()]
    
    if not checkpoints:
        return None
    
    # Sort by modification time and get the latest
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    
    return str(latest)


def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    """
    Format metrics dictionary for nice printing.
    
    Args:
        metrics: Dictionary of metric names and values
        precision: Number of decimal places
        
    Returns:
        Formatted string
    """
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{key}: {value:.{precision}f}")
        else:
            lines.append(f"{key}: {value}")
    
    return "\n".join(lines)


def calculate_trading_metrics(returns, portfolio_values, initial_value: float = 10000.0) -> Dict[str, float]:
    """
    Calculate comprehensive trading metrics.
    
    Args:
        returns: Array of returns
        portfolio_values: Array of portfolio values
        initial_value: Initial portfolio value
        
    Returns:
        Dictionary of metrics
    """
    import numpy as np
    
    metrics = {}
    
    # Total return
    final_value = portfolio_values[-1]
    metrics['total_return'] = (final_value - initial_value) / initial_value
    metrics['total_return_pct'] = metrics['total_return'] * 100
    
    # Annualized return (assuming 252 trading days)
    n_days = len(returns)
    metrics['annualized_return'] = (1 + metrics['total_return']) ** (252 / n_days) - 1
    metrics['annualized_return_pct'] = metrics['annualized_return'] * 100
    
    # Volatility
    metrics['volatility'] = np.std(returns) * np.sqrt(252)
    metrics['volatility_pct'] = metrics['volatility'] * 100
    
    # Sharpe ratio
    if metrics['volatility'] > 0:
        metrics['sharpe_ratio'] = metrics['annualized_return'] / metrics['volatility']
    else:
        metrics['sharpe_ratio'] = 0.0
    
    # Sortino ratio
    downside_returns = returns[returns < 0]
    if len(downside_returns) > 0:
        downside_std = np.std(downside_returns) * np.sqrt(252)
        if downside_std > 0:
            metrics['sortino_ratio'] = metrics['annualized_return'] / downside_std
        else:
            metrics['sortino_ratio'] = 0.0
    else:
        metrics['sortino_ratio'] = 0.0
    
    # Maximum drawdown
    cummax = np.maximum.accumulate(portfolio_values)
    drawdowns = (cummax - portfolio_values) / cummax
    metrics['max_drawdown'] = np.max(drawdowns)
    metrics['max_drawdown_pct'] = metrics['max_drawdown'] * 100
    
    # Calmar ratio
    if metrics['max_drawdown'] > 0:
        metrics['calmar_ratio'] = metrics['annualized_return'] / metrics['max_drawdown']
    else:
        metrics['calmar_ratio'] = 0.0
    
    # Win rate
    winning_days = np.sum(returns > 0)
    total_days = len(returns)
    metrics['win_rate'] = winning_days / total_days if total_days > 0 else 0.0
    metrics['win_rate_pct'] = metrics['win_rate'] * 100
    
    # Average win/loss
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    metrics['avg_win'] = np.mean(wins) if len(wins) > 0 else 0.0
    metrics['avg_loss'] = np.mean(losses) if len(losses) > 0 else 0.0
    
    # Profit factor
    total_wins = np.sum(wins) if len(wins) > 0 else 0.0
    total_losses = abs(np.sum(losses)) if len(losses) > 0 else 0.0
    if total_losses > 0:
        metrics['profit_factor'] = total_wins / total_losses
    else:
        metrics['profit_factor'] = float('inf') if total_wins > 0 else 0.0
    
    return metrics


if __name__ == '__main__':
    # Example usage
    print("Testing utility functions...")
    
    # Test config loading/saving
    test_config = {
        'gamma': 0.99,
        'lr': 5e-5,
        'fcnet_hiddens': [128, 128]
    }
    
    save_config(test_config, 'test_config.yaml')
    loaded_config = load_config('test_config.yaml')
    print(f"Config test: {loaded_config}")
    
    # Test metrics calculation
    import numpy as np
    returns = np.random.normal(0.001, 0.02, 252)
    portfolio_values = 10000 * np.exp(np.cumsum(returns))
    
    metrics = calculate_trading_metrics(returns, portfolio_values)
    print("\nTrading metrics:")
    print(format_metrics(metrics))
