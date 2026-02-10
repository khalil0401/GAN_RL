import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
from utils import *

# Q-Network
class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.model(x)

# DQN Agent
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Q-Networks (Policy and Target)
        self.q_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=DQN_LEARNING_RATE)
        self.criterion = nn.MSELoss()
        
        # Experience Replay Buffer
        self.replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)
        
        # Exploration parameters
        self.epsilon = EXPLORATION_RATE_INITIAL
        self.epsilon_decay = EXPLORATION_RATE_DECAY
        self.epsilon_min = EXPLORATION_RATE_MIN

    def select_action(self, state):
        # Epsilon-greedy strategy
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return torch.argmax(q_values).item()

    def store_experience(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def train_step(self):
        if len(self.replay_buffer) < DQN_BATCH_SIZE:
            return 0.0

        batch = random.sample(self.replay_buffer, DQN_BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states).to(DEVICE)
        actions = torch.LongTensor(actions).unsqueeze(1).to(DEVICE)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(DEVICE)
        next_states = torch.FloatTensor(next_states).to(DEVICE)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(DEVICE)

        # Eq (9): Target Q = r + gamma * max Q(s', a')
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(1)[0].unsqueeze(1)
            target_q = rewards + (1 - dones) * DISCOUNT_FACTOR_GAMMA * max_next_q

        # Current Q
        current_q = self.q_network(states).gather(1, actions)

        # Eq (11): Loss = (Target Q - Current Q)^2
        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        return loss.item()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
