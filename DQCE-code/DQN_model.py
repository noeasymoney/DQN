"""summary
DQN步骤：

- 记忆池里的数据样式
- CartPole-v0的状态由4位实数编码表示，所以第一层网络是4->50
"""
# %%
import random
from abc import ABC
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys

# Hyper Parameters
'''
BATCH_SIZE = 8
LR = 0.01                   # learning rate
EPSILON = 0.9               # greedy policy
GAMMA = 0.4                 # reward discount
TARGET_REPLACE_ITER = 7   # target update frequency
MEMORY_CAPACITY = 512
DEVICE = 3   # 指定GPU
# env = gym.make('CartPole-v0')
# env = env.unwrapped
# N_ACTIONS = 4  # 4种候选的算子
# N_STATES = 30  # 30维决策变量
use_gpu = torch.cuda.is_available()
'''


class DuelingNet(nn.Module, ABC):
    def __init__(self, inDim, outDim):
        super(DuelingNet, self).__init__()
        self.fc1 = nn.Linear(inDim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)

        self.value_fc = nn.Linear(64, 32)
        self.value_out = nn.Linear(32, 1)

        self.advantage_fc = nn.Linear(64, 32)
        self.advantage_out = nn.Linear(32, outDim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        shared = F.relu(self.fc4(x))

        value = F.relu(self.value_fc(shared))
        value = self.value_out(value)

        advantage = F.relu(self.advantage_fc(shared))
        advantage = self.advantage_out(advantage)

        advantage_mean = advantage.mean(dim=1, keepdim=True)
        return value + (advantage - advantage_mean)


class DQN(object):
    def __init__(self, inDim, outDim, BATCH_SIZE, LR, EPSILON, GAMMA, MEMORY_CAPACITY, TARGET_REPLACE_ITER,
                 alpha=0.6, beta_start=0.4, beta_increment=1e-3):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.eval_net, self.target_net = DuelingNet(inDim, outDim), DuelingNet(inDim, outDim)  # 创建评估网络和目标网络
        self.N_STATES = inDim  # 输入
        self.N_ACTIONS = outDim  # 输出
        self.learn_step_counter = 0  # 学习步骤初始化为0
        self.memory_counter = 0  # 记录存储的经验数量
        self.BATCH_SIZE = BATCH_SIZE  # DQN超参数
        self.LR = LR
        self.EPSILON = EPSILON
        self.GAMMA = GAMMA
        self.MEMORY_CAPACITY = MEMORY_CAPACITY
        self.TARGET_REPLACE_ITER = TARGET_REPLACE_ITER
        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=LR)  # 使用 Adam优化器选择步长
        self.memory = [None] * MEMORY_CAPACITY  # 优先经验回放缓冲区
        self.priorities = np.zeros(MEMORY_CAPACITY, dtype=np.float32)
        self.alpha = alpha  # PER α
        self.beta = beta_start  # PER β
        self.beta_increment = beta_increment
        self.prior_epsilon = 1e-5  # 防止零概率

        self.eval_net, self.target_net = self.eval_net.to(self.device), self.target_net.to(self.device)

    def choose_action(self, x):
        x = np.array(x, dtype=np.float32)  # 转换为数组
        if len(x) != self.N_STATES:
            raise ValueError(f"Input length ({len(x)}) must match N_STATES ({self.N_STATES})")
        x = torch.from_numpy(x).float().unsqueeze(0).to(self.device)  # 转换为 (1, N_STATES)
        if np.random.uniform() < self.EPSILON:
            with torch.no_grad():
                actions_value = self.eval_net.forward(x)
                actions_value = actions_value.cpu()
                action = torch.max(actions_value, 1)[1].item()  # 选择最大值动作
                print(f"choose_action: x.shape={x.shape}, actions_value.shape={actions_value.shape}, action={action}")
        else:
            action = np.random.randint(0, self.N_ACTIONS)
        return action

    def store_transition(self, s, a, r, s_):
        s = np.array(s, dtype=np.float32)
        s_ = np.array(s_, dtype=np.float32)
        transition = (s, int(a), float(r), s_)
        idx = self.memory_counter % self.MEMORY_CAPACITY
        self.memory[idx] = transition

        max_priority = self.priorities.max() if self.memory_counter > 0 else 1.0
        self.priorities[idx] = max_priority if max_priority > 0 else 1.0
        self.memory_counter += 1

    def learn(self):
        memory_size = min(self.memory_counter, self.MEMORY_CAPACITY)
        if memory_size < self.BATCH_SIZE:
            return 0.0

        if self.learn_step_counter % self.TARGET_REPLACE_ITER == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter += 1

        valid_priorities = self.priorities[:memory_size]
        if valid_priorities.sum() == 0:
            valid_priorities[:] = 1.0
        scaled_priorities = valid_priorities ** self.alpha
        sampling_prob = scaled_priorities / scaled_priorities.sum()
        indices = np.random.choice(memory_size, self.BATCH_SIZE, p=sampling_prob)
        transitions = [self.memory[idx] for idx in indices]

        batch_s = torch.from_numpy(np.vstack([t[0] for t in transitions])).float().to(self.device)
        batch_a = torch.from_numpy(np.array([t[1] for t in transitions], dtype=np.int64)).unsqueeze(1).to(self.device)
        batch_r = torch.from_numpy(np.array([t[2] for t in transitions], dtype=np.float32)).unsqueeze(1).to(self.device)
        batch_s_ = torch.from_numpy(np.vstack([t[3] for t in transitions])).float().to(self.device)

        weights = (memory_size * sampling_prob[indices]) ** (-self.beta)
        weights = weights / weights.max()
        weights = torch.from_numpy(weights.astype(np.float32)).unsqueeze(1).to(self.device)

        q_eval = self.eval_net(batch_s).gather(1, batch_a)
        with torch.no_grad():
            q_next = self.target_net(batch_s_).max(1)[0].unsqueeze(1)
            q_target = batch_r + self.GAMMA * q_next

        td_errors = q_target - q_eval
        loss = (weights * td_errors.pow(2)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        new_priorities = np.abs(td_errors.detach().cpu().numpy()).flatten() + self.prior_epsilon
        for idx, priority in zip(indices, new_priorities):
            self.priorities[idx] = priority

        self.beta = min(1.0, self.beta + self.beta_increment)
        print('train loss MSE=', loss.item())
        return float(loss.item())
