

# RL Training for Acrobot and CartPole using Dualing DQN

This project provides a script for training reinforcement learning agents on the Acrobot-v1 and CartPole-v1 environments using **Dueling Deep Q-Learning (Dueling DQN)** with customizable hyperparameters. It generates plots for rewards, average rewards, and regret across episodes, with shaded regions representing ±1 standard deviation.

## Features

- Train RL agents on Acrobot-v1 or CartPole-v1 environments.
- Implement **Dueling DQN** with two types of advantage calculation:
  - **Type 1 (Avg Advantage Calculation)**: Average of the advantage values.
  - **Type 2 (Max Advantage Calculation)**: Maximum of the advantage values.
  - Make use of a shared network for value and advantage calculateion and then conbine then to get the Q values
- Plot rewards, average rewards, and regret with shaded ±1 standard deviation areas.
- Adjustable hyperparameters for fine-tuning the training process.

## Requirements

To run the project, you'll need the following Python packages:

- `torch`: For building and training the neural network models.
- `gymnasium`: For reinforcement learning environments like Acrobot and CartPole.
- `numpy`: For numerical operations.
- `matplotlib`: For plotting the results.
- `wandb`: For experiment tracking and logging.
- `argparse`: For parsing command-line arguments.

Install these dependencies by running:

```bash
pip install torch gymnasium numpy matplotlib wandb
```

Alternatively, you can install by

```bash
pip install -r requirements.txt
```

## Usage

To train an RL agent, run the script with the desired environment and hyperparameters. You can specify the environment (`acrobot` or `cartpole`), the number of episodes, and other parameters.

```bash
python main.py --env acrobot --ddtype 1 --episodes 2000 --target_update_freq 10 --batch_size 64 --replay_size 10000 --hidden_dim 128 --lr 0.001 --gamma 0.99 --epsilon_start 1.0 --epsilon_min 0.01 --epsilon_decay 0.995
```

### Arguments

- `--env`: The environment to train on. Options are `acrobot` or `cartpole`. (Required)
- `--ddtype`: Type of Dueling DQN to use for advantage calculation. Options are:
  - `1`: Average advantage calculation (default).
  - `2`: Max advantage calculation.
- `--episodes`: Number of episodes to train for. Default is `2000`.
- `--target_update_freq`: Frequency to update the target network. Default is `10`.
- `--batch_size`: Batch size for training. Default is `64`.
- `--replay_size`: Size of the replay buffer. Default is `10000`.
- `--hidden_dim`: Hidden layer dimension for the neural network. Default is `128`.
- `--lr`: Learning rate. Default is `0.001`.
- `--gamma`: Discount factor. Default is `0.99`.
- `--epsilon_start`: Starting epsilon for epsilon-greedy action selection. Default is `1.0`.
- `--epsilon_min`: Minimum epsilon. Default is `0.01`.
- `--epsilon_decay`: Epsilon decay factor. Default is `0.995`.

### Example

To train the agent on the `acrobot` environment for 2000 episodes using average advantage calculation (`ddtype=1`), you would run the following command:

```bash
python train_rl_agent.py --env acrobot --ddtype 1 --episodes 2000 --batch_size 64 --hidden_dim 128 --lr 0.001
```

### Output

- The script will generate plots for:
  - **Rewards per Episode**
  - **Average Rewards**
  - **Regret per Episode**

These plots will be displayed with the ±1 standard deviation area shaded.

## File Structure

```
.
├── main.py 
├── requirements.txt   
└── readme.md           
```

