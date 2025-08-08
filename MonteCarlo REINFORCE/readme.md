# REINFORCE Training for Acrobot and CartPole (With and Without Baseline)

This project provides a training script(main.py) for reinforcement learning using the **REINFORCE** algorithm on the **Acrobot-v1** and **CartPole-v1** environments from Gymnasium. It supports both versions of REINFORCE: with a baseline and without a baseline. The project also includes performance visualizations and cumulative regret analysis with ±1 standard deviation shaded regions for robust evaluation.

## Features

- Implements **REINFORCE** with:
  - **No Baseline** variant
  - **Baseline** variant using a value function approximator (neural network)
  
- Trains on both **Acrobot-v1** and **CartPole-v1** environments from Gymnasium.
- Runs across multiple seeds for more robust evaluation.
- Generates the following visualizations:
  - **Reward per episode plots**
  - **Smoothed average reward curves**
  - **Cumulative regret plots**
  - All plots include **±1 standard deviation** shaded regions for statistical robustness.
  
- Fully configurable hyperparameters via command-line arguments.

## Requirements

To run the project, you will need the following Python packages:

- `torch`
- `gymnasium`
- `numpy`
- `matplotlib`
- `pandas`
- `wandb`
- `tqdm`
- `argparse`

You can install all dependencies by running:

```bash
pip install -r requirement.txt
```

## Usage

To train an agent using **REINFORCE** (with or without a baseline), run the following command:

```bash
python main.py --env acrobot --run_mode compare --episodes 1000
```

###  Command Line Arguments
Default arguments will run acrobots best hyperparams

| Argument                   | Description                                                       | Type        | Default     |
|----------------------------|-------------------------------------------------------------------|-------------|-------------|
| `--env`                     | Environment to train on (`acrobot` or `cartpole`)                 | `str`       | `acrobot`   |
| `--run_mode`                | Run mode: `baseline`, `nobaseline`, or `compare`                  | `str`       | `compare`   |
| `--episodes`                | Number of training episodes                                       | `int`       | `1000`      |
| `--gamma`                   | Discount factor for future rewards                                | `float`     | `0.99`      |

#### No-Baseline Specific Arguments

| Argument                   | Description                                                       | Type        | Default     |
|----------------------------|-------------------------------------------------------------------|-------------|-------------|
| `--nobaseline_alpha`        | Learning rate multiplier for REINFORCE without baseline           | `float`     | `0.5`       |
| `--nobaseline_lr`           | Learning rate for the policy network                              | `float`     | `1e-3`      |
| `--nobaseline_hidden_sizes` | Hidden layer sizes for the policy network                         | `list[int]` | `[256, 128]`|

#### Baseline Specific Arguments

| Argument                   | Description                                                       | Type        | Default     |
|----------------------------|-------------------------------------------------------------------|-------------|-------------|
| `--baseline_alpha`          | Learning rate multiplier for REINFORCE with baseline              | `float`     | `0.1`       |
| `--baseline_lr`             | Learning rate for both policy and baseline networks               | `float`     | `1e-3`      |
| `--baseline_hidden_sizes`   | Hidden layer sizes for both the policy and baseline networks     | `list[int]` | `[256, 128]`|

### Output

The script will generate and save the following plots:

- `reinforce_comparison_plot.png` — Rewards per episode comparison.
- `smoothened_reinforce_comparison_plot.png` — Running average reward with smoothing (window=50).
- `cumultaive_regret_reinforce_comparison_plot.png` — Cumulative regret over episodes.

All graphs will include shaded regions representing **±1 standard deviation**.

### File Structure
```
.
├── main.py                   # Main training script
├── readme.md                 # Read me File
├── *.ipynb                   # Reference Jupyter notebooks (examples, experiments)
└── requirement.txt           # Python dependencies
```
