import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import torch.optim as optim
import wandb
import random
import matplotlib.pyplot as plt
import argparse

class policyNetwork(nn.Module):
  def __init__(self,stateSize,actionSize,hiddenLayer,hiddenSizes):
    super(policyNetwork,self).__init__()

    self.inputLayer = nn.Linear(stateSize,hiddenSizes[0])
    self.hiddenLayer = []
    for i in range(hiddenLayer-1):
      self.hiddenLayer.append(nn.Linear(hiddenSizes[i],hiddenSizes[i+1]))
    self.outputLayer = nn.Linear(hiddenSizes[hiddenLayer-1],actionSize)

  def forward(self,state):
    x = F.relu(self.inputLayer(state))
    for layer in self.hiddenLayer:
      x = F.relu(layer(x))
    x = self.outputLayer(x)
    return F.softmax(x,dim=-1)

  def get_action(self,state):
    probs = self.forward(state)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action)

def reinforce_no_baseline(env, policy_net, optimizer, gamma=0.99, episodes=500, normalize_returns=True, alpha=0.01,seed=0):
  all_returns = []
  recent_rewards = []

  for ep in tqdm(range(episodes), desc="Training Episodes"):
    log_probs = []
    rewards = []

    state, _ = env.reset(seed=seed)
    done = False

    while not done:
      state_tensor = torch.as_tensor(state, dtype=torch.float32)
      action, log_prob = policy_net.get_action(state_tensor)

      next_state, reward, terminated, truncated, _ = env.step(action)
      done = terminated or truncated

      log_probs.append(log_prob)
      rewards.append(reward)
      state = next_state

    # Efficient computation of returns
    returns = torch.zeros(len(rewards), dtype=torch.float32)
    G = 0
    for t in range(len(rewards) - 1, -1, -1):
      G = rewards[t] + gamma * G
      returns[t] = G

    if normalize_returns:
      returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    # Policy gradient loss
    loss = -alpha * torch.sum(torch.stack(log_probs) * returns)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Logging
    episode_reward = sum(rewards)
    all_returns.append(episode_reward)
    recent_rewards.append(episode_reward)
    if len(recent_rewards) > 100:
        recent_rewards.pop(0)

    if ep % 50 == 0:
      avg = sum(recent_rewards) / len(recent_rewards)
      print(f"Episode {ep}, Average Reward (last 100): {avg:.2f}")

  return all_returns

# Baseline Network

class BaselineNetwork(nn.Module):
  def __init__(self, state_dim, hidden_sizes):
    super(BaselineNetwork, self).__init__()

    self.layers = nn.ModuleList()
    input_dim = state_dim

    for h in hidden_sizes:
      self.layers.append(nn.Linear(input_dim, h))
      input_dim = h

    self.output_layer = nn.Linear(input_dim, 1)  # Scalar value output

  def forward(self, state):
    x = state
    for layer in self.layers:
      x = F.relu(layer(x))
    x = self.output_layer(x)
    return x.squeeze(-1)

def reinforce_with_baseline(env, policy_net, baseline_net, policy_optimizer, baseline_optimizer, gamma=0.99, episodes=500, normalize_returns=True, alpha=0.01,seed=0):
  all_returns = []
  recent_rewards = []

  for ep in tqdm(range(episodes), desc="Training Episodes"):
      log_probs = []
      rewards = []
      values = []
      states = []

      state, _ = env.reset(seed=seed)
      done = False

      while not done:
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        action, log_prob = policy_net.get_action(state_tensor)
        value = baseline_net(state_tensor.unsqueeze(0))

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        log_probs.append(log_prob)
        rewards.append(reward)
        values.append(value.squeeze(-1))
        states.append(state_tensor)

        state = next_state

      # Compute the returns (G)
      returns = torch.zeros(len(rewards), dtype=torch.float32)
      G = 0
      for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * G
        returns[t] = G

      # Normalize returns for stability (optional)
      if normalize_returns:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

      # Compute the advantage (returns - baseline value)
      values = torch.stack(values)
      advantages = returns - values.detach()

      policy_loss = -alpha * torch.sum(torch.stack(log_probs) * advantages)

      # Value loss for the baseline network
      value_loss = torch.nn.functional.mse_loss(values, returns)

      # Update the policy network
      policy_optimizer.zero_grad()
      policy_loss.backward()
      policy_optimizer.step()

      # Update the baseline network
      baseline_optimizer.zero_grad()
      value_loss.backward()
      baseline_optimizer.step()

      # Logging
      episode_reward = sum(rewards)
      all_returns.append(episode_reward)
      recent_rewards.append(episode_reward)

      if len(recent_rewards) > 100:
        recent_rewards.pop(0)

      if ep % 50 == 0:
        avg = sum(recent_rewards) / len(recent_rewards)
        print(f"Episode {ep}, Average Reward (last 100): {avg:.2f}")

  return all_returns

def plot_mean_std(returns_list, label):
  arr = np.array(returns_list)  # shape: (5, episodes)
  mean = np.mean(arr, axis=0)
  std = np.std(arr, axis=0)
  x = np.arange(len(mean))
  plt.plot(x, mean, label=label)
  plt.fill_between(x, mean - std, mean + std, alpha=0.2)

def run_with_seeds(env,run_fn, best_params, use_baseline=False, seeds=[0,1,2,3,4]):
  all_returns = []
  for seed in seeds:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    env.reset(seed=seed)

    policy_net = policyNetwork(best_params["state_dim"],best_params["action_dim"],best_params["hidden_layers"],best_params["hidden_sizes"])
    optimizer = optim.Adam(policy_net.parameters(), lr=best_params["lr"])

    if use_baseline:
        value_net = BaselineNetwork(best_params["state_dim"], best_params["hidden_sizes"])
        value_optimizer = optim.Adam(value_net.parameters(), lr=best_params["lr"])
        returns = run_fn(env, policy_net, value_net, optimizer, value_optimizer,gamma=best_params["gamma"],episodes=best_params["episodes"],alpha=best_params["alpha"])
    else:
        returns = run_fn(env, policy_net, optimizer,gamma=best_params["gamma"],episodes=best_params["episodes"],alpha=best_params["alpha"])
    all_returns.append(returns)
  return all_returns

def running_average(data, window=50):
    return np.convolve(data, np.ones(window)/window, mode='valid')
    
def plot_smoothed_returns(returns_list, label, smooth_window=50):
    arr = np.array(returns_list)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)

    mean_smooth = running_average(mean, window=smooth_window)
    std_smooth = running_average(std, window=smooth_window)

    x = np.arange(len(mean_smooth))
    plt.plot(x, mean_smooth, label=label)
    plt.fill_between(x, mean_smooth - std_smooth, mean_smooth + std_smooth, alpha=0.2)

def get_args():
    parser = argparse.ArgumentParser(
        description="Train REINFORCE on a Gym environment under one of three conditions: baseline only, no-baseline only, or both (comparison)"
    )
    
    # Common configuration
    parser.add_argument('--env', type=str, choices=['acrobot', 'cartpole'], default="acrobot", help="Environment to train on Reinforce Algo")                        
    parser.add_argument("--run_mode", type=str, choices=["baseline", "nobaseline", "compare"], default="compare",
                        help="Run mode: 'baseline', 'nobaseline', or 'compare'")

    # Shared Hyperparameters
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--episodes", type=float, default=1000)

    # No-Baseline Configs
    parser.add_argument("--nobaseline_alpha", type=int, default=0.5)
    parser.add_argument("--nobaseline_lr", type=float, default=1e-3)
    parser.add_argument("--nobaseline_hidden_sizes", type=int, nargs="+", default=[256, 128])

    # Baseline Configs
    parser.add_argument("--baseline_alpha", type=int, default=0.1)
    parser.add_argument("--baseline_lr", type=float, default=1e-3)
    parser.add_argument("--baseline_hidden_sizes", type=int, nargs="+", default=[256, 128])

    return parser.parse_args()

def compute_cumulative_regret(returns_list, optimal_return=-100):
  regrets = []
  for rewards in returns_list:
    instant_regret = [optimal_return - r for r in rewards]
    cumulative_regret = np.cumsum(instant_regret)
    regrets.append(cumulative_regret)
  return regrets

def main():
    args = get_args()

    env_name_map = {
      "cartpole": "CartPole-v1",
      "acrobot": "Acrobot-v1"
    }
    env = gym.make(env_name_map[args.env])
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    seeds = []
    if args.env =="acrobot":
      seeds = [0,16,23,27,43]
    else:
      seeds = [0,1,2,3,4]
    
    returns_nobaseline = []
    returns_baseline = []

    if args.run_mode in ["nobaseline", "compare"]:
        print("Running REINFORCE without baseline...")
        params_nobaseline = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hidden_layers": len(args.nobaseline_hidden_sizes),
            "hidden_sizes": args.nobaseline_hidden_sizes,
            "episodes": args.episodes,
            "gamma": args.gamma,
            "lr": args.nobaseline_lr,
            "alpha": args.nobaseline_alpha
        }
        returns_nobaseline = run_with_seeds(env, reinforce_no_baseline, params_nobaseline, use_baseline=False, seeds=seeds)
        plot_mean_std(returns_nobaseline, label="No Baseline")

    if args.run_mode in ["baseline", "compare"]:
        print("Running REINFORCE with baseline...")
        params_baseline = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "hidden_layers": len(args.baseline_hidden_sizes),
            "hidden_sizes": args.baseline_hidden_sizes,
            "episodes": args.episodes,
            "gamma": args.gamma,
            "lr": args.baseline_lr,
            "alpha": args.baseline_alpha
        }
        returns_baseline = run_with_seeds(env, reinforce_with_baseline, params_baseline, use_baseline=True, seeds=seeds)
        plot_mean_std(returns_baseline, label="With Baseline")

    plt.xlabel("Episodes")
    plt.ylabel("Average Return")
    plt.title(f"REINFORCE Comparison on {args.env}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("reinforce_comparison_plot.png")
    plt.show()

    plt.figure(figsize=(10, 6))

    # --- Plot ---
    optimal_return = 500

    if args.env =="acrobot":
      optimal_return = -100

    if args.run_mode in ["nobaseline", "compare"]:
      plot_smoothed_returns(returns_nobaseline, "REINFORCE (No Baseline)")
    
    if args.run_mode in ["baseline", "compare"]:
      plot_smoothed_returns(returns_baseline, "REINFORCE (With Baseline)")

    plt.xlabel("Episode")
    plt.ylabel("Running Average Reward")
    plt.title("Comparison of REINFORCE (With vs Without Baseline) With Average running window of 50")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("smoothened_reinforce_comparison_plot.png")
    plt.show()

    ## Plotting


    plt.figure(figsize=(10, 6))

    if args.run_mode in ["nobaseline", "compare"]:
      regrets_nobaseline = compute_cumulative_regret(returns_nobaseline)
      plot_mean_std(regrets_nobaseline, "Cumulative Regret (No Baseline)")
    
    if args.run_mode in ["baseline", "compare"]:
      regrets_baseline = compute_cumulative_regret(returns_baseline)
      plot_mean_std(regrets_baseline, "Cumulative Regret (With Baseline)")

    plt.xlabel("Episode")
    plt.ylabel("Cumulative Regret")
    plt.title("Cumulative Regret: REINFORCE With vs Without Baseline")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("cumultaive_regret_reinforce_comparison_plot.png")
    plt.show()



if __name__ == "__main__":
  main()