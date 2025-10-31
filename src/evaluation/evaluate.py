"""
Evaluation script for trained trading agents.

This script loads a trained model and evaluates its performance on test data.
"""

import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List
import json

import ray
from ray.rllib.algorithms.algorithm import Algorithm

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.environment import create_tensortrade_env
from src.data import load_and_prepare_data


class AgentEvaluator:
    """
    Evaluates trained RL agents on test data.
    """
    
    def __init__(self, checkpoint_path: str, data_path: str):
        """
        Initialize evaluator.
        
        Args:
            checkpoint_path: Path to model checkpoint
            data_path: Path to evaluation data
        """
        self.checkpoint_path = checkpoint_path
        self.data_path = data_path
        self.algorithm = None
        
    def load_agent(self):
        """Load trained agent from checkpoint."""
        print(f"Loading agent from: {self.checkpoint_path}")
        
        # Initialize Ray
        ray.init(ignore_reinit_error=True)
        
        # Load algorithm
        self.algorithm = Algorithm.from_checkpoint(self.checkpoint_path)
        
        print("Agent loaded successfully!")
    
    def evaluate_episode(self, env) -> Dict[str, Any]:
        """
        Evaluate agent on a single episode.
        
        Args:
            env: Trading environment
            
        Returns:
            Dictionary of episode metrics
        """
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        portfolio_values = []
        actions_taken = []
        rewards = []
        
        while not (done or truncated):
            # Get action from policy
            action = self.algorithm.compute_single_action(obs)
            
            # Step environment
            obs, reward, done, truncated, info = env.step(action)
            
            # Track metrics
            episode_reward += reward
            episode_length += 1
            rewards.append(reward)
            actions_taken.append(action)
            
            if 'total_value' in info:
                portfolio_values.append(info['total_value'])
        
        # Calculate metrics
        metrics = {
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            'final_portfolio_value': portfolio_values[-1] if portfolio_values else 0,
            'total_return': (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0] if portfolio_values else 0,
            'max_portfolio_value': max(portfolio_values) if portfolio_values else 0,
            'min_portfolio_value': min(portfolio_values) if portfolio_values else 0,
        }
        
        # Calculate returns-based metrics
        if len(portfolio_values) > 1:
            returns = np.diff(portfolio_values) / portfolio_values[:-1]
            
            # Sharpe ratio
            if np.std(returns) > 0:
                sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
                metrics['sharpe_ratio'] = sharpe
            
            # Max drawdown
            cummax = np.maximum.accumulate(portfolio_values)
            drawdowns = (cummax - portfolio_values) / cummax
            metrics['max_drawdown'] = np.max(drawdowns)
            
            # Volatility
            metrics['volatility'] = np.std(returns) * np.sqrt(252)
        
        # Get final info
        if 'total_pnl' in info:
            metrics['total_pnl'] = info['total_pnl']
        if 'total_trades' in info:
            metrics['total_trades'] = info['total_trades']
        
        return metrics
    
    def evaluate(self, num_episodes: int = 10) -> pd.DataFrame:
        """
        Evaluate agent over multiple episodes.
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            DataFrame with evaluation results
        """
        if self.algorithm is None:
            self.load_agent()
        
        # Load evaluation data
        print("Loading evaluation data...")
        _, test_df = load_and_prepare_data(
            data_path=self.data_path,
            train_ratio=0.8,
            normalize=True,
            add_features=False
        )
        
        # Create environment
        env_config = {
            'data': test_df,
            'initial_balance': 10000.0,
            'commission': 0.001,
            'window_size': 10,
        }
        env = create_tensortrade_env(env_config)
        
        # Run evaluations
        results = []
        print(f"\nRunning {num_episodes} evaluation episodes...")
        
        for i in range(num_episodes):
            print(f"Episode {i+1}/{num_episodes}...", end=' ')
            metrics = self.evaluate_episode(env)
            metrics['episode'] = i + 1
            results.append(metrics)
            print(f"Reward: {metrics['episode_reward']:.2f}")
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        # Calculate summary statistics
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        print(df.describe())
        
        return df
    
    def save_results(self, results: pd.DataFrame, output_dir: str = 'results/evaluation'):
        """
        Save evaluation results to file.
        
        Args:
            results: DataFrame with evaluation results
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results
        results_file = output_path / 'evaluation_results.csv'
        results.to_csv(results_file, index=False)
        print(f"\nDetailed results saved to: {results_file}")
        
        # Save summary statistics
        summary = results.describe()
        summary_file = output_path / 'evaluation_summary.csv'
        summary.to_csv(summary_file)
        print(f"Summary statistics saved to: {summary_file}")
        
        # Save metrics as JSON
        metrics_dict = {
            'mean_reward': float(results['episode_reward'].mean()),
            'std_reward': float(results['episode_reward'].std()),
            'mean_return': float(results['total_return'].mean()),
            'mean_sharpe': float(results['sharpe_ratio'].mean()) if 'sharpe_ratio' in results else None,
            'mean_max_drawdown': float(results['max_drawdown'].mean()) if 'max_drawdown' in results else None,
        }
        
        metrics_file = output_path / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        print(f"Metrics saved to: {metrics_file}")
    
    def cleanup(self):
        """Clean up resources."""
        if self.algorithm:
            self.algorithm.stop()
        ray.shutdown()


def compare_agents(checkpoint_paths: List[str], 
                  data_path: str,
                  num_episodes: int = 10) -> pd.DataFrame:
    """
    Compare multiple trained agents.
    
    Args:
        checkpoint_paths: List of checkpoint paths
        data_path: Path to evaluation data
        num_episodes: Number of evaluation episodes per agent
        
    Returns:
        DataFrame comparing agent performance
    """
    comparison_results = []
    
    for i, checkpoint_path in enumerate(checkpoint_paths):
        print(f"\n{'='*80}")
        print(f"Evaluating Agent {i+1}: {checkpoint_path}")
        print(f"{'='*80}")
        
        evaluator = AgentEvaluator(checkpoint_path, data_path)
        results = evaluator.evaluate(num_episodes)
        
        # Add agent identifier
        results['agent'] = f"Agent_{i+1}"
        results['checkpoint'] = checkpoint_path
        
        comparison_results.append(results)
        evaluator.cleanup()
    
    # Combine results
    combined_df = pd.concat(comparison_results, ignore_index=True)
    
    # Print comparison summary
    print("\n" + "="*80)
    print("AGENT COMPARISON")
    print("="*80)
    
    summary = combined_df.groupby('agent').agg({
        'episode_reward': ['mean', 'std'],
        'total_return': ['mean', 'std'],
        'sharpe_ratio': 'mean' if 'sharpe_ratio' in combined_df else lambda x: None,
        'max_drawdown': 'mean' if 'max_drawdown' in combined_df else lambda x: None,
    })
    
    print(summary)
    
    return combined_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained RL trading agent')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='data/sample_data.csv',
                       help='Path to evaluation data')
    parser.add_argument('--num-episodes', type=int, default=10,
                       help='Number of evaluation episodes')
    parser.add_argument('--output-dir', type=str, default='results/evaluation',
                       help='Output directory for results')
    parser.add_argument('--compare', nargs='+', type=str,
                       help='Compare multiple checkpoints (provide multiple paths)')
    
    args = parser.parse_args()
    
    if args.compare:
        # Compare multiple agents
        results = compare_agents(
            checkpoint_paths=args.compare,
            data_path=args.data,
            num_episodes=args.num_episodes
        )
        
        # Save comparison results
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path / 'comparison_results.csv', index=False)
        print(f"\nComparison results saved to: {output_path / 'comparison_results.csv'}")
    
    else:
        # Evaluate single agent
        evaluator = AgentEvaluator(args.checkpoint, args.data)
        results = evaluator.evaluate(num_episodes=args.num_episodes)
        evaluator.save_results(results, output_dir=args.output_dir)
        evaluator.cleanup()
