import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from collections import deque
import random
import matplotlib.pyplot as plt
import wandb
import argparse
import re
class replayBuffer:
  def __init__(self,buffer_size,batch_size):
    self.buffer_size = buffer_size
    self.batch_size = batch_size
    self.memory = deque(maxlen=buffer_size)
  def add_entry(self,state,action,reward,next_state,done):
    self.memory.append((state,action,reward,next_state,done))
  def get_batch(self):
    state,action,reward,next_state,done=zip(*random.sample(self.memory,self.batch_size))
    return np.array(state),np.array(action),np.array(reward),np.array(next_state),np.array(done)
  def __len__(self):
    return len(self.memory)
  
class dualingDQN(nn.Module):
  def __init__(self, input_size,action_size,hidden_dim=128):
    super().__init__()
    self.fe=nn.Sequential(nn.Linear(input_size,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,hidden_dim),nn.ReLU())
    self.value=nn.Sequential(nn.Linear(hidden_dim,hidden_dim//2),nn.ReLU(),nn.Linear(hidden_dim//2,1))
    self.adv=nn.Sequential(nn.Linear(hidden_dim,hidden_dim//2),nn.ReLU(),nn.Linear(hidden_dim//2,action_size))
class dualingDQN_type1(dualingDQN):
  def __init__(self, input_size,action_size,hidden_dim=128):
    super().__init__(input_size,action_size,hidden_dim)
    print("Type 1")
  def forward(self,state):
    feature_extraction=self.fe(state)
    value=self.value(feature_extraction)
    adv=self.adv(feature_extraction)
    return value+(adv-adv.mean(dim=1,keepdim=True))
  
class dualingDQN_type2(dualingDQN):
  def __init__(self, input_size,action_size,hidden_dim=128):
    super().__init__(input_size,action_size,hidden_dim)
    print("Type 2")
  def forward(self,state):
    feature_extraction=self.fe(state)
    value=self.value(feature_extraction)
    adv=self.adv(feature_extraction)
    return value+(adv-adv.max(dim=1,keepdim=True)[0])
class DDQN_Agent:
  def __init__(self,state_size,action_size,dd_type=1,lr=0.001,gamma=0.99,epsilon_start=1.0,epsilon_min=0.01,epsilon_decay=0.995,replay_size=10000,batch_size=64) :
    self.state_size=state_size
    self.action_size=action_size
    self.gamma=gamma
    self.epsilon=epsilon_start
    self.epsilon_min=epsilon_min
    self.epsilon_decay=epsilon_decay
    if dd_type==1:
      self.q_network=dualingDQN_type1(state_size,action_size)
      self.target=dualingDQN_type1(state_size,action_size)
    else:
      self.q_network=dualingDQN_type2(state_size,action_size)
      self.target=dualingDQN_type2(state_size,action_size)
    self.optimizer=torch.optim.Adam(self.q_network.parameters(),lr=lr)
    self.replay_buffer=replayBuffer(replay_size,batch_size)
  def push(self,state,action,reward,next_state,done):
    self.replay_buffer.add_entry(state,action,reward,next_state,done)
  def action_selection(self,state):
    if random.random()<self.epsilon:
      return random.choice(np.arange(self.action_size))
    else:
      state=torch.tensor(state,dtype=torch.float32).unsqueeze(0)
      with torch.no_grad():
        return torch.argmax(self.q_network(state)).item()
  def train(self):
    if len(self.replay_buffer)<self.replay_buffer.batch_size:
      return
    states,actions,rewards,next_states,dones=self.replay_buffer.get_batch()
    states=torch.tensor(states,dtype=torch.float32)
    actions=torch.tensor(actions,dtype=torch.int64)
    rewards=torch.tensor(rewards,dtype=torch.float32)
    next_states=torch.tensor(next_states,dtype=torch.float32)
    dones=torch.tensor(dones,dtype=torch.float32)

    cur_Q=self.q_network(states).gather(1,actions.unsqueeze(1))
    with torch.no_grad():
      next_Q=self.target(next_states).max(1)[0]
      target_Q=rewards+self.gamma*next_Q*(1-dones)
    loss=F.smooth_l1_loss(cur_Q.squeeze(),target_Q) #huber los mentioned in DQN slides seems to give better perfomance than mse
    # loss = F.mse_loss(cur_Q.squeeze(), target_Q)

    self.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(self.q_network.parameters(),1)#usually performed for different RL algorithms and seems to give good results
    self.optimizer.step()
    return loss.item()
  def update_target(self):
    self.target.load_state_dict(self.q_network.state_dict())
  def decay_epsilon(self):
    self.epsilon=max(self.epsilon_min,self.epsilon_decay*self.epsilon)


def train_cartpolev1(ddtype=1,episodes=2000,target_update_freq=10,batch_size=64,replay_size=10000,hidden_dim=128,lr=0.001,gamma=0.99,epsilon_start=1.0,epsilon_min=0.01,epsilon_decay=0.995,wandblog=False,seed=41):
  env=gym.make('CartPole-v1')
  state_size=env.observation_space.shape[0]
  action_size=env.action_space.n
  DDagent=DDQN_Agent(state_size=state_size,action_size=action_size,dd_type=ddtype,lr=lr,gamma=gamma,epsilon_start=epsilon_start,epsilon_min=epsilon_min,epsilon_decay=epsilon_decay)
  # replay_buffer=replayBuffer(replay_size,batch_size)
  rewards=[]
  avg_rewars=[]
  
  cumulative_regret=0
  regret=[]
  for episode in range(episodes):
    state,_=env.reset(seed=seed)
    episode_reward=0
    done=False
    while not done:
      action=DDagent.action_selection(state)
      next_state,reward,terminated,truncated,info=env.step(action)
      done= terminated or truncated
      # modified_reward = reward if not (done or truncated) else -10 # reward shaping
      # replay_buffer.push(state,action,reward,next_state,done)
      DDagent.push(state,action,reward,next_state,done)
      state=next_state
      episode_reward+=reward
      loss=DDagent.train()

    DDagent.decay_epsilon()
    if episode%target_update_freq==0:
      DDagent.update_target()
    rewards.append(episode_reward)
    avg_reward=np.mean(rewards[-100:])
    avg_rewars.append(avg_reward)
    cumulative_regret+=500-episode_reward
    regret.append(cumulative_regret)
    if wandblog:
      wandb.log({
              "episode": episode,
              "reward": episode_reward,
              # "avg_reward_100": avg_reward,
              # "epsilon": DDagent.epsilon
          })
    if episode % 100 == 0:
        print(f"Episode {episode}, Reward: {episode_reward}, Avg Reward: {avg_reward:.2f}, Epsilon: {DDagent.epsilon:.3f}")
    if avg_reward>=475 and episode>=100:
      print(f"Environment solved in {episode} episodes!")
      break
  env.close()
  if wandblog:
    
      wandb.log({"cumulative_regret": cumulative_regret})
  return rewards,avg_rewars,DDagent,regret


def train_Acrobotv1(ddtype=1,episodes=2000,target_update_freq=10,batch_size=64,replay_size=10000,hidden_dim=128,lr=0.001,gamma=0.99,epsilon_start=1.0,epsilon_min=0.01,epsilon_decay=0.995,wandblog=False,seed=41):
  env=gym.make('Acrobot-v1')
  state_size=env.observation_space.shape[0]
  action_size=env.action_space.n
  DDagent=DDQN_Agent(state_size=state_size,action_size=action_size,dd_type=ddtype,lr=lr,gamma=gamma,epsilon_start=epsilon_start,epsilon_min=epsilon_min,epsilon_decay=epsilon_decay)
  # replay_buffer=replayBuffer(replay_size,batch_size)
  rewards=[]
  avg_rewars=[]
  cumulative_regret=0
  regret=[]
  for episode in range(episodes):
    state,_=env.reset(seed=seed)
    episode_reward=0
    done=False
    while not done:
      action=DDagent.action_selection(state)
      next_state,reward,terminated,truncated,info=env.step(action)
      done= terminated or truncated
      # modified_reward = reward if not (done or truncated) else -10 # reward shaping
      # replay_buffer.push(state,action,reward,next_state,done)
      DDagent.push(state,action,reward,next_state,done)
      state=next_state
      episode_reward+=reward
      loss=DDagent.train()

    DDagent.decay_epsilon()
    cumulative_regret-=episode_reward
    regret.append(cumulative_regret)
    if episode%target_update_freq==0:
      DDagent.update_target()
    rewards.append(episode_reward)
    avg_reward=np.mean(rewards[-100:])
    avg_rewars.append(avg_reward)
    if wandblog:
      wandb.log({
              "episode": episode,
              "reward": episode_reward,
              # "avg_reward_100": avg_reward,
              # "epsilon": DDagent.epsilon
          })
    if episode % 100 == 0:
        print(f"Episode {episode}, Reward: {episode_reward}, Avg Reward: {avg_reward:.2f}, Epsilon: {DDagent.epsilon:.3f}")
    if avg_reward>=475 and episode>=100:
      print(f"Environment solved in {episode} episodes!")
      break
  env.close()
    
  if wandblog:
      wandb.log({"cumulative_regret": cumulative_regret})
  return rewards,avg_rewars,DDagent,regret



def pad_rows(rewards_array, pad_value=0):
    rewards_list = [list(row) for row in rewards_array]
    max_len = max(len(row) for row in rewards_list)
    padded = [row + [pad_value] * (max_len - len(row)) for row in rewards_list]
    return np.array(padded)
def pad_to_max_length(arrays, pad_value=np.nan):
    max_len = max(len(arr) for arr in arrays)
    padded = [np.concatenate([arr, [pad_value] * (max_len - len(arr))]) for arr in arrays]
    return np.vstack(padded)

def plot_with_std(mean, var, title, ylabel, xlabel='Episodes'):
    std = np.sqrt(var)
    episodes = np.arange(len(mean))
    filename = re.sub(r'\s+', '_', title) + '.jpg'
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, mean, label='Mean')
    plt.fill_between(episodes, mean - std, mean + std, alpha=0.3, label='±1 Std Dev')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)  
    plt.show()
def main():
    parser = argparse.ArgumentParser(description="Train an RL agent on Acrobot-v1 or CartPole-v1")

    parser.add_argument('--env', type=str, choices=['acrobot', 'cartpole'], required=True, help="Environment to train on")
    parser.add_argument('--ddtype', type=int, default=1,help="Type1 Avg,Type 2 max")
    parser.add_argument('--episodes', type=int, default=2000)
    parser.add_argument('--target_update_freq', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--replay_size', type=int, default=10000)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--epsilon_start', type=float, default=1.0)
    parser.add_argument('--epsilon_min', type=float, default=0.01)
    parser.add_argument('--epsilon_decay', type=float, default=0.995)

    args = parser.parse_args()



    rewards_list = []
    avg_rewards_list = []
    regret_list = []
    for i in range(5):
      print(f"run:{i}")
      if args.env == 'acrobot':
          rewards, avg_rewards, DDagent, regret=train_Acrobotv1(args.ddtype,args.episodes,args.target_update_freq,args.batch_size,args.replay_size,args.hidden_dim,args.lr,args.gamma,args.epsilon_start,args.epsilon_min,args.epsilon_decay,wandblog=False,seed=i)
      elif args.env == 'cartpole':
          rewards, avg_rewards, DDagent, regret=train_cartpolev1(args.ddtype,args.episodes,args.target_update_freq,args.batch_size,args.replay_size,args.hidden_dim,args.lr,args.gamma,args.epsilon_start,args.epsilon_min,args.epsilon_decay,wandblog=False,seed=i)
      rewards_list.append(rewards)
      avg_rewards_list.append(avg_rewards)
      regret_list.append(regret)
    
    rewards_array = pad_to_max_length(rewards_list)
    avg_rewards_array = pad_to_max_length(avg_rewards_list)
    regret_array = pad_to_max_length(regret_list)
    r1_mean, r1_var = np.nanmean(rewards_array, axis=0), np.nanvar(rewards_array, axis=0)
    a1_mean, a1_var = np.nanmean(avg_rewards_array, axis=0), np.nanvar(avg_rewards_array, axis=0)
    g1_mean, g1_var = np.nanmean(regret_array, axis=0), np.nanvar(regret_array, axis=0)

    plot_with_std(r1_mean, r1_var, title='Rewards per Episode', ylabel='Reward')
    plot_with_std(a1_mean, a1_var, title='Average Rewards', ylabel='Avg Reward')
    plot_with_std(g1_mean, g1_var, title='Regret per Episode', ylabel='Regret')




if __name__ == "__main__":
    main()
