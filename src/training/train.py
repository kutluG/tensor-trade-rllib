"""
Training script with Ray RLlib and Tune for hyperparameter optimization.

This script demonstrates how to train a PPO agent on a TensorTrade environment
with automated hyperparameter tuning using Ray Tune.
"""

import os
import argparse
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

import ray
from ray import tune
from ray.tune import CLIReporter
from ray.tune.schedulers import ASHAScheduler
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.env_context import EnvContext

# Import custom environment
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.environment import create_tensortrade_env
from src.data import load_and_prepare_data


def create_env(config: EnvContext) -> 'TensorTradeEnv':
    """
    Environment creator function for Ray.
    
    Args:
        config: Environment configuration from Ray
        
    Returns:
        TensorTradeEnv instance
    """
    # Load data based on mode (train or eval)
    mode = config.get('mode', 'train')
    data_path = config.get('data_path', 'data/sample_data.csv')
    
    # Load and split data
    train_df, test_df = load_and_prepare_data(
        data_path=data_path,
        train_ratio=0.8,
        normalize=True,
        add_features=False
    )
    
    # Select appropriate dataset
    df = train_df if mode == 'train' else test_df
    
    # Create environment configuration
    env_config = {
        'data': df,
        'initial_balance': config.get('initial_balance', 10000.0),
        'commission': config.get('commission', 0.001),
        'window_size': config.get('window_size', 10),
    }
    
    return create_tensortrade_env(env_config)


def train_ppo(config: Dict[str, Any], 
              checkpoint_dir: str = None,
              data_path: str = 'data/sample_data.csv') -> None:
    """
    Training function for a single trial.
    
    Args:
        config: Hyperparameter configuration for this trial
        checkpoint_dir: Directory to save checkpoints
        data_path: Path to training data
    """
    # Configure PPO algorithm
    ppo_config = (
        PPOConfig()
        .environment(
            env='tensortrade_env',
            env_config={
                'mode': 'train',
                'data_path': data_path,
                'initial_balance': 10000.0,
                'commission': 0.001,
                'window_size': config.get('window_size', 10),
            }
        )
        .framework('torch')
        .training(
            gamma=config.get('gamma', 0.99),
            lr=config.get('lr', 5e-5),
            train_batch_size=config.get('train_batch_size', 4000),
            sgd_minibatch_size=config.get('sgd_minibatch_size', 128),
            num_sgd_iter=config.get('num_sgd_iter', 30),
            entropy_coeff=config.get('entropy_coeff', 0.01),
            vf_loss_coeff=config.get('vf_loss_coeff', 1.0),
            clip_param=config.get('clip_param', 0.3),
            model={
                'fcnet_hiddens': config.get('fcnet_hiddens', [128, 128]),
                'fcnet_activation': config.get('fcnet_activation', 'relu'),
                'vf_share_layers': False,
            }
        )
        .rollouts(
            num_rollout_workers=config.get('num_workers', 2),
            num_envs_per_worker=1,
            observation_filter=config.get('observation_filter', 'MeanStdFilter'),
        )
        .resources(
            num_gpus=config.get('num_gpus', 0),
            num_cpus_per_worker=1,
        )
        .evaluation(
            evaluation_interval=10,
            evaluation_duration=10,
            evaluation_num_workers=1,
            evaluation_config={
                'env_config': {
                    'mode': 'eval',
                    'data_path': data_path,
                }
            }
        )
        .reporting(
            min_sample_timesteps_per_iteration=1000,
        )
    )
    
    # Build algorithm
    algo = ppo_config.build()
    
    # Load checkpoint if exists
    if checkpoint_dir:
        checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint')
        algo.restore(checkpoint_path)
    
    # Training loop
    max_iterations = config.get('max_iterations', 100)
    
    for iteration in range(max_iterations):
        result = algo.train()
        
        # Report metrics to Ray Tune
        tune.report(
            episode_reward_mean=result['episode_reward_mean'],
            episode_reward_max=result['episode_reward_max'],
            episode_reward_min=result['episode_reward_min'],
            episode_len_mean=result['episode_len_mean'],
            episodes_this_iter=result['episodes_this_iter'],
            training_iteration=iteration,
        )
        
        # Save checkpoint periodically
        if (iteration + 1) % 10 == 0:
            checkpoint = algo.save()
            print(f"Checkpoint saved at: {checkpoint}")
    
    algo.stop()


def run_hyperparameter_search(config_path: str, 
                              num_samples: int = 10,
                              max_concurrent_trials: int = 4) -> None:
    """
    Run hyperparameter search with Ray Tune.
    
    Args:
        config_path: Path to hyperparameter configuration file
        num_samples: Number of hyperparameter configurations to try
        max_concurrent_trials: Maximum parallel trials
    """
    # Load hyperparameter configuration
    with open(config_path, 'r') as f:
        search_config = yaml.safe_load(f)
    
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    
    # Register custom environment
    from ray.tune.registry import register_env
    register_env('tensortrade_env', create_env)
    
    # Define hyperparameter search space
    param_space = {
        # Discount factor
        'gamma': tune.choice(search_config.get('gamma', [0.95, 0.99, 0.999])),
        
        # Learning rate
        'lr': tune.choice(search_config.get('lr', [1e-5, 5e-5, 1e-4])),
        
        # Network architecture
        'fcnet_hiddens': tune.choice(search_config.get('fcnet_hiddens', [[64, 64], [128, 128], [256, 128]])),
        
        # Mini-batch size
        'sgd_minibatch_size': tune.choice(search_config.get('sgd_minibatch_size', [128, 256, 512])),
        
        # Training batch size
        'train_batch_size': tune.choice(search_config.get('train_batch_size', [4000, 8000])),
        
        # Entropy coefficient (exploration)
        'entropy_coeff': tune.choice(search_config.get('entropy_coeff', [0.0, 0.01, 0.05])),
        
        # Number of workers
        'num_workers': search_config.get('num_workers', 2),
        
        # Number of GPUs
        'num_gpus': search_config.get('num_gpus', 0),
        
        # Observation filter
        'observation_filter': search_config.get('observation_filter', 'MeanStdFilter'),
        
        # Max iterations
        'max_iterations': search_config.get('max_iterations', 100),
    }
    
    # Configure ASHA scheduler for early stopping
    scheduler = ASHAScheduler(
        metric='episode_reward_mean',
        mode='max',
        max_t=param_space['max_iterations'],
        grace_period=10,
        reduction_factor=2,
    )
    
    # Configure reporter
    reporter = CLIReporter(
        metric_columns=['episode_reward_mean', 'episode_reward_max', 'episode_len_mean', 'training_iteration'],
        max_report_frequency=30,
    )
    
    # Create results directory
    results_dir = Path('results') / datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Run hyperparameter search
    print("Starting hyperparameter search...")
    print(f"Search space: {param_space}")
    print(f"Number of trials: {num_samples}")
    print(f"Results directory: {results_dir}")
    
    analysis = tune.run(
        train_ppo,
        name='ppo_tensortrade_tuning',
        config=param_space,
        num_samples=num_samples,
        scheduler=scheduler,
        progress_reporter=reporter,
        local_dir=str(results_dir),
        max_concurrent_trials=max_concurrent_trials,
        checkpoint_freq=10,
        checkpoint_at_end=True,
        verbose=1,
    )
    
    # Print best results
    best_trial = analysis.get_best_trial('episode_reward_mean', 'max', 'last')
    print("\n" + "="*80)
    print("BEST TRIAL RESULTS")
    print("="*80)
    print(f"Best trial config: {best_trial.config}")
    print(f"Best trial final reward: {best_trial.last_result['episode_reward_mean']:.2f}")
    print(f"Best trial checkpoint: {best_trial.checkpoint}")
    
    # Save best config
    best_config_path = results_dir / 'best_config.yaml'
    with open(best_config_path, 'w') as f:
        yaml.dump(best_trial.config, f)
    print(f"\nBest configuration saved to: {best_config_path}")
    
    # Generate summary report
    df = analysis.results_df
    summary_path = results_dir / 'summary.csv'
    df.to_csv(summary_path)
    print(f"Summary report saved to: {summary_path}")
    
    ray.shutdown()


def train_single_agent(config_path: str, output_dir: str = 'checkpoints') -> None:
    """
    Train a single agent with fixed hyperparameters.
    
    Args:
        config_path: Path to training configuration file
        output_dir: Directory to save checkpoints
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    
    # Register custom environment
    from ray.tune.registry import register_env
    register_env('tensortrade_env', create_env)
    
    # Train agent
    print("Training single agent with configuration:")
    print(yaml.dump(config, indent=2))
    
    train_ppo(config, data_path=config.get('data_path', 'data/sample_data.csv'))
    
    ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train RL trading agent with PPO')
    parser.add_argument('--config', type=str, default='config/hyperparameters.yaml',
                       help='Path to hyperparameter configuration file')
    parser.add_argument('--mode', type=str, choices=['tune', 'train'], default='tune',
                       help='Training mode: tune (hyperparameter search) or train (single agent)')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='Number of hyperparameter configurations to try (tune mode)')
    parser.add_argument('--max-concurrent', type=int, default=2,
                       help='Maximum concurrent trials (tune mode)')
    parser.add_argument('--output-dir', type=str, default='checkpoints',
                       help='Output directory for checkpoints (train mode)')
    
    args = parser.parse_args()
    
    if args.mode == 'tune':
        run_hyperparameter_search(
            config_path=args.config,
            num_samples=args.num_samples,
            max_concurrent_trials=args.max_concurrent
        )
    else:
        train_single_agent(
            config_path=args.config,
            output_dir=args.output_dir
        )
