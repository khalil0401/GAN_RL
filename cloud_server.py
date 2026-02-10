import torch
from gan import GAN
from federated import FederatedServer
from dqn import QNetwork
from utils import *

class CloudServer:
    def __init__(self, state_dim, action_dim):
        self.gan = GAN(feature_dim=state_dim)
        
        # Global DQN Model
        self.global_dqn = QNetwork(state_dim, action_dim).to(DEVICE)
        self.aggregator = FederatedServer(self.global_dqn)
        self.fog_nodes = []
        
    def add_fog_node(self, fog_node):
        self.fog_nodes.append(fog_node)

    def train_gan(self, real_attack_samples):
        """
        Train GAN on real attack samples to generate synthetic ones.
        """
        d_loss, g_loss = self.gan.train_step(real_attack_samples)
        return d_loss, g_loss

    def generate_synthetic_attacks(self, n_samples):
        """
        Generate synthetic attacks to improve Edge/Fog training (simulated distribution).
        """
        return self.gan.generate_attack_samples(n_samples)

    def maximize_global_accuracy(self):
        """
        Aggregate models from Fog nodes.
        """
        fog_models = [node.local_global_model for node in self.fog_nodes]
        self.aggregator.aggregate_models(fog_models)
        
    def broadcast_global_model(self):
        """
        Send global model to Fog nodes.
        """
        global_weights = self.global_dqn.state_dict()
        for fog in self.fog_nodes:
            fog.update_edge_models(global_weights)
            
    def get_global_model(self):
        return self.global_dqn

    def save_models(self, directory="saved_models"):
        import os
        if not os.path.exists(directory):
            os.makedirs(directory)
            
        torch.save(self.global_dqn.state_dict(), os.path.join(directory, "global_dqn.pth"))
        torch.save(self.gan.generator.state_dict(), os.path.join(directory, "gan_generator.pth"))
        torch.save(self.gan.discriminator.state_dict(), os.path.join(directory, "gan_discriminator.pth"))
        print(f"Models saved to {directory}/")
