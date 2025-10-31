"""Main package initialization."""

__version__ = "1.0.0"
__author__ = "TensorTrade RL Team"
__description__ = "Reinforcement Learning Trading Agent with TensorTrade and Ray RLlib"

# Import key components for easy access
from .environment import (
    TensorTradeEnv,
    create_tensortrade_env,
    create_reward_scheme
)
from .data import (
    DataLoader,
    FeatureEngine,
    load_and_prepare_data
)

__all__ = [
    'TensorTradeEnv',
    'create_tensortrade_env',
    'create_reward_scheme',
    'DataLoader',
    'FeatureEngine',
    'load_and_prepare_data',
]
