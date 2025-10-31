# Getting Started with TensorTrade RL Trading Agent

This guide will help you get started with building and training your RL trading agent.

## Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Generate Sample Data

If you don't have your own market data, generate sample data:

```powershell
python -c "from src.data.data_loader import create_sample_data; create_sample_data('data/sample_data.csv', num_days=1000)"
```

### 3. Run Your First Training

Start with hyperparameter tuning:

```powershell
python src/training/train.py --mode tune --num-samples 5 --config config/hyperparameters.yaml
```

Or train a single agent with fixed parameters:

```powershell
python src/training/train.py --mode train --config config/training_config.yaml
```

### 4. Evaluate Your Model

Once training is complete, evaluate the best model:

```powershell
python src/evaluation/evaluate.py --checkpoint <path-to-checkpoint> --data data/sample_data.csv --num-episodes 10
```

## Understanding TensorTrade

### Core Components

1. **Exchange**: Simulates the market
   - Handles order execution
   - Manages price feeds
   - Applies commissions and slippage

2. **Portfolio**: Tracks your holdings
   - Cash balance
   - Asset positions
   - Performance metrics

3. **Action Scheme**: Defines how the agent can trade
   - **Discrete**: Buy/Sell/Hold
   - **Continuous**: Variable position sizes
   - **Managed Risk**: Automatic stop-loss/take-profit

4. **Reward Scheme**: What the agent optimizes
   - **Simple Profit**: Direct PnL
   - **Risk-Adjusted**: Sharpe/Sortino ratio
   - **Custom**: Your own objectives

### Environment Workflow

```
1. Agent observes market state (OHLCV data + portfolio state)
2. Agent chooses action (buy/sell/hold or position size)
3. Environment executes action
4. Environment calculates reward
5. Repeat until episode ends
```

## Hyperparameter Tuning

### Key Hyperparameters

1. **Discount Factor (γ)**
   - Range: 0.95 - 0.999
   - Higher = more long-term focus
   - Lower = more immediate rewards

2. **Learning Rate**
   - Range: 1e-5 - 1e-4
   - Higher = faster but less stable
   - Lower = slower but more stable

3. **Network Size (fcnet_hiddens)**
   - Small [64, 64]: Fast, simple patterns
   - Medium [128, 128]: Balanced
   - Large [256, 256]: Complex patterns, more data needed

4. **Mini-batch Size**
   - Range: 128 - 512
   - Larger = more stable gradients, more memory
   - Smaller = faster updates, noisier

### Search Strategies

1. **Grid Search**: Try all combinations
   ```python
   gamma: [0.95, 0.99, 0.999]
   lr: [1e-5, 5e-5, 1e-4]
   ```

2. **Random Search**: Sample randomly
   ```python
   gamma: tune.uniform(0.95, 0.999)
   lr: tune.loguniform(1e-5, 1e-4)
   ```

3. **Bayesian Optimization**: Smart search using past results

## Action Schemes Explained

### 1. Simple Discrete Actions

```python
action_scheme = SimpleOrders()
# Actions: 0 = Hold, 1 = Buy, 2 = Sell
```

**Pros**: Easy to learn, clear interpretation
**Cons**: Fixed position sizes, all-or-nothing

### 2. Continuous Actions

```python
action_scheme = ContinuousActions()
# Action: [-1.0, 1.0] where -1 = full sell, 1 = full buy
```

**Pros**: Flexible position sizing
**Cons**: More complex to learn

### 3. Managed Risk Actions

```python
action_scheme = ManagedRiskOrders(
    stop_loss=0.05,    # 5% stop loss
    take_profit=0.10   # 10% take profit
)
```

**Pros**: Automatic risk management
**Cons**: Less flexible

## Reward Schemes Explained

### 1. Simple Profit

```python
reward = current_portfolio_value - previous_portfolio_value
```

**Pros**: Simple, direct
**Cons**: May encourage risky behavior

### 2. Risk-Adjusted Returns

#### Sharpe Ratio
```python
reward = (mean_return - risk_free_rate) / std_return
```
**Use when**: You want consistent returns with controlled volatility

#### Sortino Ratio
```python
reward = (mean_return - risk_free_rate) / downside_std
```
**Use when**: You care more about downside risk than upside volatility

#### Calmar Ratio
```python
reward = mean_return / max_drawdown
```
**Use when**: You want to minimize maximum drawdown

### 3. Profit with Penalty

```python
reward = profit - trade_penalty * num_trades - drawdown_penalty
```

**Use when**: You want to discourage over-trading and excessive drawdowns

## Best Practices

### 1. Data Preparation

- ✅ Use separate train/test sets (80/20 split)
- ✅ Normalize features (z-score or min-max)
- ✅ Add technical indicators (MA, RSI, MACD)
- ❌ Don't look ahead (avoid future data leakage)

### 2. Training

- ✅ Start with small network, increase if needed
- ✅ Use observation normalization (MeanStdFilter)
- ✅ Monitor multiple metrics (reward, Sharpe, drawdown)
- ✅ Save checkpoints frequently
- ❌ Don't overfit to training data

### 3. Evaluation

- ✅ Test on completely unseen data
- ✅ Run multiple evaluation episodes
- ✅ Compare against buy-and-hold benchmark
- ✅ Check transaction costs and slippage
- ❌ Don't cherry-pick results

### 4. Production

- ✅ Use walk-forward validation
- ✅ Monitor live performance
- ✅ Have a risk management system
- ✅ Paper trade before live trading
- ❌ Don't deploy without thorough testing

## Common Issues and Solutions

### Issue 1: Agent always holds (no trades)

**Solutions**:
- Increase entropy coefficient (more exploration)
- Reduce trade penalties
- Check if reward signal is strong enough
- Verify action scheme is working

### Issue 2: Training is unstable

**Solutions**:
- Reduce learning rate
- Use observation normalization
- Increase batch size
- Clip gradients

### Issue 3: Poor generalization to test set

**Solutions**:
- Reduce network size (reduce overfitting)
- Add more training data
- Use regularization (dropout, weight decay)
- Simplify reward function

### Issue 4: Out of memory

**Solutions**:
- Reduce batch size
- Reduce number of workers
- Use smaller network
- Enable gradient checkpointing

## Example Configurations

### Quick Prototyping
```yaml
ppo:
  fcnet_hiddens: [64, 64]
  train_batch_size: 2000
training:
  max_iterations: 50
```

### Production Training
```yaml
ppo:
  fcnet_hiddens: [256, 256]
  train_batch_size: 8000
training:
  max_iterations: 500
resources:
  num_gpus: 1
```

### Conservative Trading
```yaml
reward_scheme:
  type: "risk_adjusted"
  algorithm: "sortino"
ppo:
  gamma: 0.999
  entropy_coeff: 0.0
```

### Aggressive Trading
```yaml
reward_scheme:
  type: "simple"
ppo:
  gamma: 0.95
  entropy_coeff: 0.05
```

## Next Steps

1. **Experiment with different action schemes**
   - Try discrete vs continuous actions
   - Compare performance

2. **Test various reward functions**
   - Simple profit vs risk-adjusted
   - Create custom reward schemes

3. **Add more features**
   - Technical indicators (RSI, MACD, Bollinger Bands)
   - Market sentiment indicators
   - Volume-based features

4. **Try different RL algorithms**
   - Compare PPO with SAC, TD3, A3C
   - Benchmark against each other

5. **Deploy in paper trading**
   - Test with live data feeds
   - Monitor performance in real-time
   - Refine based on results

## Resources

- [TensorTrade Documentation](https://tensortrade-ng.io)
- [Ray RLlib Documentation](https://docs.ray.io/en/latest/rllib/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Reinforcement Learning Book](http://incompleteideas.net/book/)

## Getting Help

If you encounter issues:

1. Check the logs in `results/` directory
2. Review TensorBoard: `tensorboard --logdir=results/`
3. Verify your data format and features
4. Start with simple configurations
5. Review the examples in `config/examples.yaml`

Happy Trading! 🚀
