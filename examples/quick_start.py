"""
Quick Start Example - Train and Evaluate a Trading Agent

This script demonstrates the complete workflow:
1. Generate or load sample data
2. Train an agent with Ray RLlib and PPO
3. Evaluate the trained agent
4. Visualize results

Usage:
    python examples/quick_start.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from src.data import create_sample_data, load_and_prepare_data
from src.utils import setup_logging, calculate_trading_metrics, format_metrics

# Setup logging
setup_logging(log_level='INFO')

print("="*80)
print("TENSORTR ADE RL TRADING AGENT - QUICK START")
print("="*80)

# Step 1: Generate sample data
print("\n[Step 1/5] Generating sample market data...")
data_path = Path('data/sample_data.csv')
data_path.parent.mkdir(parents=True, exist_ok=True)

if not data_path.exists():
    df = create_sample_data(
        output_path=str(data_path),
        num_days=1000,
        initial_price=100.0,
        volatility=0.02
    )
    print(f"✓ Sample data created: {data_path}")
else:
    print(f"✓ Using existing data: {data_path}")

# Step 2: Prepare data
print("\n[Step 2/5] Loading and preparing data...")
train_df, test_df = load_and_prepare_data(
    data_path=str(data_path),
    train_ratio=0.8,
    normalize=False,
    add_features=False
)
print(f"✓ Training set: {len(train_df)} samples")
print(f"✓ Testing set: {len(test_df)} samples")

# Step 3: Information about training
print("\n[Step 3/5] Training Setup")
print("-" * 80)
print("""
To train your agent, you have two options:

OPTION A: Hyperparameter Tuning (Recommended)
-------------------------------------------
Run this command to search for the best hyperparameters:

    python src/training/train.py --mode tune --num-samples 10 --config config/hyperparameters.yaml

This will:
- Try 10 different hyperparameter combinations
- Use Ray Tune for efficient search
- Save the best configuration
- Take approximately 1-2 hours (depending on your hardware)

OPTION B: Single Agent Training (Faster)
---------------------------------------
Run this command to train with fixed hyperparameters:

    python src/training/train.py --mode train --config config/training_config.yaml

This will:
- Train a single agent with predefined hyperparameters
- Take approximately 30-60 minutes
- Good for quick prototyping

Key Hyperparameters to Tune:
- gamma (discount factor): 0.95-0.999
- learning_rate: 1e-5 to 1e-4
- fcnet_hiddens (network size): [64,64] to [256,256]
- sgd_minibatch_size: 128-512

Monitor Training:
    tensorboard --logdir=results/

The training process will:
1. Create a TensorTrade environment with your data
2. Train a PPO agent using Ray RLlib
3. Evaluate on test data periodically
4. Save checkpoints every 10 iterations
5. Track metrics: episode reward, Sharpe ratio, max drawdown
""")

# Step 4: Information about evaluation
print("\n[Step 4/5] Evaluation")
print("-" * 80)
print("""
After training, evaluate your agent:

    python src/evaluation/evaluate.py --checkpoint <path-to-checkpoint> --data data/sample_data.csv --num-episodes 10

This will:
- Load your trained agent
- Run 10 evaluation episodes on test data
- Calculate performance metrics:
  * Total return
  * Sharpe ratio
  * Maximum drawdown
  * Win rate
  * Profit factor
- Save results to results/evaluation/

Compare Multiple Agents:
    python src/evaluation/evaluate.py --compare checkpoint1 checkpoint2 checkpoint3 --data data/sample_data.csv

Generate Visualizations:
    python src/evaluation/visualize.py
""")

# Step 5: Simple demonstration with random agent (no training required)
print("\n[Step 5/5] Simple Demonstration with Random Agent")
print("-" * 80)
print("Let's demonstrate a simple trading simulation without training...")

# Simulate random trading
np.random.seed(42)
initial_balance = 10000.0
prices = test_df['Close'].values[:100]
returns = []
portfolio_values = [initial_balance]

position = 0  # 0 = no position, 1 = long
for i in range(1, len(prices)):
    # Random action
    action = np.random.choice([0, 1, 2], p=[0.6, 0.2, 0.2])  # Hold, Buy, Sell
    
    # Calculate return
    if position == 1:  # If we have a position
        ret = (prices[i] - prices[i-1]) / prices[i-1]
        returns.append(ret)
        portfolio_values.append(portfolio_values[-1] * (1 + ret))
    else:
        returns.append(0)
        portfolio_values.append(portfolio_values[-1])
    
    # Update position
    if action == 1:  # Buy
        position = 1
    elif action == 2:  # Sell
        position = 0

# Calculate metrics
returns = np.array(returns)
metrics = calculate_trading_metrics(returns, portfolio_values, initial_balance)

print("\nRandom Agent Performance (100 steps):")
print(format_metrics(metrics, precision=4))

print("\n" + "="*80)
print("NEXT STEPS")
print("="*80)
print("""
1. ✓ Data is ready: data/sample_data.csv
2. → Train your agent (see options above)
3. → Evaluate and compare models
4. → Visualize performance
5. → Fine-tune hyperparameters
6. → Deploy in paper trading

For more detailed information:
- Read README.md for complete documentation
- Check GETTING_STARTED.md for step-by-step guide
- Explore config/examples.yaml for different scenarios
- Review src/ directory for implementation details

Happy Trading! 🚀
""")

# Create a quick reference card
quick_ref = """
=== QUICK REFERENCE ===

Generate Data:
    python -c "from src.data.data_loader import create_sample_data; create_sample_data('data/sample_data.csv', 1000)"

Train with Tuning:
    python src/training/train.py --mode tune --num-samples 10

Train Single Agent:
    python src/training/train.py --mode train

Evaluate Model:
    python src/evaluation/evaluate.py --checkpoint <path> --data data/sample_data.csv

View Training Progress:
    tensorboard --logdir=results/

Key Files:
    config/hyperparameters.yaml    - Hyperparameter search space
    config/training_config.yaml    - Single agent configuration
    config/examples.yaml           - Example configurations
    src/environment/env_wrapper.py - Environment implementation
    src/environment/rewards.py     - Reward schemes
    src/training/train.py          - Training script
    src/evaluation/evaluate.py     - Evaluation script
"""

# Save quick reference
with open('QUICK_REFERENCE.txt', 'w') as f:
    f.write(quick_ref)

print("\n✓ Quick reference saved to: QUICK_REFERENCE.txt")
