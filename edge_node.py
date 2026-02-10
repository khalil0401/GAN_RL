import torch
import numpy as np
from dqn import DQNAgent
from utils import *

class EdgeNode:
    def __init__(self, node_id, state_dim, action_dim):
        self.node_id = node_id
        self.agent = DQNAgent(state_dim, action_dim)
        self.battery = BATTERY_CAPACITY_EDGE_MAH
        self.data_processed = 0
        self.local_data_buffer = [] # Simulating local data storage
        
    def process_data(self, data_stream):
        """
        Simulate processing of data stream.
        Returns state representation.
        """
        # Simulate feature extraction (using random for stub or pass-through)
        # In a real system, this would extract features from multimedia data.
        # Here we assume data_stream is already feature vectors or we map it.
        state = data_stream # Assumed to be a feature vector
        
        # Energy consumption model (Simplified)
        # Eq (17): E_total = E_acq + E_detect + E_decision
        energy_cost = 0.5 # mAh per processing step (simplified constant)
        self.battery -= energy_cost
        
        return state

    def detect_and_respond(self, state, risk_level):
        """
        Uses DQN to select an action based on state.
        Returns action and calculated reward.
        """
        action = self.agent.select_action(state)
        
        # Calculate Reward (Eq 15): R = alpha * delta_risk - beta * Cost
        # Simulation:
        # Action 0: Do nothing
        # Action 1: Block
        # Action 2: Alert
        
        cost = 0
        delta_risk = 0
        
        if action == 0: # Do nothing
            cost = 0
            if risk_level > 0.5: # Malware present
                delta_risk = -1.0 # Risk increased/Maintained
            else:
                delta_risk = 0.1 # Correctly did nothing
        elif action == 1: # Block
            cost = 0.5
            if risk_level > 0.5:
                delta_risk = 1.0 # Successfully blocked
            else:
                delta_risk = -0.5 # False Positive (blocked benign)
        elif action == 2: # Alert
            cost = 0.2
            if risk_level > 0.5:
                delta_risk = 0.8 # Successfully alerted
            else:
                delta_risk = -0.2 # False Positive
                
        reward = ALPHA * delta_risk - BETA * cost
        
        return action, reward

    def train_local(self):
        """
        Train the local DQN model.
        """
        loss = self.agent.train_step()
        return loss

    def get_model(self):
        return self.agent.q_network
    
    def update_model(self, global_state_dict):
        self.agent.q_network.load_state_dict(global_state_dict)
        self.agent.update_target_network() # Sync target after global update
