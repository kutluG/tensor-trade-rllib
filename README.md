# TensorTrade RL Trading Agent with Ray RLlib

A reinforcement learning trading agent built with TensorTrade and Ray RLlib for automated hyperparameter tuning.

## 🎯 What is TensorTrade?

**TensorTrade** is an open-source Python framework for building and training trading agents using reinforcement learning. It provides:

- **Modular Architecture**: Composable components (exchanges, instruments, wallets, portfolios)
- **Flexible Action Schemes**: Discrete (buy/sell/hold), continuous (position sizing), or managed-risk actions
- **Reward Schemes**: Profit-based, risk-adjusted (Sharpe ratio), or custom reward functions
- **Exchange Simulation**: Realistic trading environment with slippage, fees, and order management
- **RL Integration**: Compatible with Gym interface for easy integration with popular RL libraries

### Core Concepts

1. **Exchange**: Simulates a market with price feeds and order execution
2. **Instrument**: Trading assets (stocks, crypto, forex, etc.)
3. **Wallet**: Manages cash and asset balances
4. **Portfolio**: Tracks positions and performance
5. **Action Scheme**: Defines how the agent can interact (e.g., SimpleOrders, ManagedRiskOrders)
6. **Reward Scheme**: Defines what the agent optimizes (e.g., PBR - Position-Based Return, Risk-Adjusted Return)

## 🚀 Project Features

- ✅ Ray RLlib integration for distributed training
- ✅ Ray Tune for hyperparameter optimization
- ✅ PPO algorithm with configurable hyperparameters
- ✅ Separate training and evaluation datasets
- ✅ Custom TensorTrade environment wrapper
- ✅ Comprehensive monitoring and visualization
- ✅ Configurable action and reward schemes

## 📁 Project Structure

```
tensor_trade/
├── config/                     # Configuration files
│   ├── hyperparameters.yaml   # Hyperparameter search space
│   └── training_config.yaml   # Training configuration
├── src/
│   ├── environment/           # TensorTrade environment
│   │   ├── env_wrapper.py    # Ray-compatible environment wrapper
│   │   └── rewards.py        # Custom reward schemes
│   ├── data/                  # Data utilities
│   │   ├── data_loader.py    # Load and preprocess market data
│   │   └── features.py       # Feature engineering
│   ├── training/              # Training scripts
│   │   ├── train.py          # Main training script with Ray Tune
│   │   └── callbacks.py      # Custom training callbacks
│   └── evaluation/            # Evaluation utilities
│       ├── evaluate.py       # Model evaluation script
│       └── visualize.py      # Performance visualization
├── data/                      # Sample data directory
├── checkpoints/               # Model checkpoints
├── results/                   # Training results and logs
├── requirements.txt
└── README.md
```

## 🔧 Installation

```bash
pip install -r requirements.txt
```

## 📊 Usage

### 1. Prepare Data

Place your market data (CSV format) in the `data/` directory with columns:
- `Date` (or timestamp)
- `Open`, `High`, `Low`, `Close`
- `Volume`

### 2. Configure Hyperparameters

Edit `config/hyperparameters.yaml` to define your search space:

```yaml
discount_factor: [0.95, 0.99, 0.999]
learning_rate: [1e-5, 5e-5, 1e-4]
fcnet_hiddens: [[64, 64], [128, 128], [256, 128]]
mini_batch_size: [128, 256, 512]
```

### 3. Train with Hyperparameter Tuning

```bash
python src/training/train.py --config config/training_config.yaml
```

### 4. Evaluate Best Model

```bash
python src/evaluation/evaluate.py --checkpoint checkpoints/best_model
```

## 🎛️ Hyperparameter Tuning

The project uses **Ray Tune** to efficiently search the hyperparameter space:

- **Algorithm**: PPO (Proximal Policy Optimization)
- **Search Strategy**: Grid search or random search
- **Metrics**: Episode reward mean, min, max
- **Checkpointing**: Saves best-performing models

### Key Hyperparameters

1. **Discount Factor (γ)**: Controls future reward importance (0.95-0.999)
2. **Learning Rate**: Step size for policy updates (1e-5 to 1e-4)
3. **Network Architecture**: Hidden layer sizes (e.g., [128, 128])
4. **Mini-batch Size**: Samples per training update (128-512)
5. **Entropy Coefficient**: Exploration vs exploitation balance
6. **GAE Lambda**: Generalized Advantage Estimation parameter

## 🎯 Action Schemes

### 1. Discrete Actions
- **Simple**: Buy, Sell, Hold
- **Multi-discrete**: Buy/Sell with multiple position sizes

### 2. Continuous Actions
- **Position Sizing**: Continuous values for trade size (-1 to 1)
- **Portfolio Allocation**: Percentage allocation across assets

### 3. Managed-Risk Actions
- **Stop-Loss/Take-Profit**: Automatic risk management
- **Position Limits**: Maximum position size constraints

## 🏆 Reward Schemes

### 1. Simple PnL (Profit and Loss)
- Direct profit/loss from trades
- Simple but may encourage high-risk behavior

### 2. Risk-Adjusted Returns
- **Sharpe Ratio**: Return per unit of risk
- **Sortino Ratio**: Downside risk-adjusted return

### 3. Custom Rewards
- Combine multiple objectives (profit, risk, drawdown)
- Penalize excessive trading (transaction costs)

## 📈 Monitoring

Training progress is monitored via:
- **TensorBoard**: Real-time metrics and learning curves
- **Ray Dashboard**: Resource utilization and trial status
- **Custom Callbacks**: Episode statistics and portfolio snapshots

```bash
# View TensorBoard
tensorboard --logdir=results/
```

## ⚙️ Technical Notes

### Resource Management
- **Workers**: Set `num_workers` based on CPU cores
- **GPUs**: Enable with `num_gpus` parameter
- **Batch Size**: Balance memory usage and training speed

### Observation Filters
- **MeanStdFilter**: Normalize observations for stable training
- **NoFilter**: Use raw observations if pre-normalized

### Avoiding Overfitting
- Separate training/evaluation datasets (e.g., 80/20 split)
- Use walk-forward validation for time-series data
- Monitor evaluation metrics during training
- Early stopping based on evaluation performance

## 📚 References

- [TensorTrade Documentation](https://tensortrade-ng.io)
- [Ray RLlib Documentation](https://docs.ray.io/en/latest/rllib/index.html)
- [Ray Tune Documentation](https://docs.ray.io/en/latest/tune/index.html)

## 📝 Example Workflow

1. **Data Preparation**: Load historical price data and engineer features
2. **Environment Setup**: Configure TensorTrade environment with action/reward schemes
3. **Hyperparameter Search**: Use Ray Tune to find optimal configurations
4. **Training**: Train PPO agent with best hyperparameters
5. **Evaluation**: Test on held-out data and analyze performance
6. **Deployment**: Export model and integrate with trading system

## 🔍 Next Steps

- Experiment with different action schemes (discrete vs continuous)
- Try various reward functions (Sharpe ratio, max drawdown)
- Add transaction costs and slippage for realism
- Implement walk-forward validation
- Test on multiple assets/markets
- Deploy best model with live paper trading

## 📜 License

MIT License
