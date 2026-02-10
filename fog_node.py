from federated import FederatedServer
from dqn import QNetwork
from utils import DEVICE

class FogNode:
    def __init__(self, node_id, state_dim, action_dim):
        self.node_id = node_id
        # Fog maintains an intermediate global model for its region
        self.local_global_model = QNetwork(state_dim, action_dim).to(DEVICE)
        self.aggregator = FederatedServer(self.local_global_model)
        self.edge_nodes = []
        
    def add_edge_node(self, edge_node):
        self.edge_nodes.append(edge_node)
        
    def aggregate_edge_models(self):
        """
        Aggregates models from connected edge nodes.
        """
        edge_models = [node.get_model() for node in self.edge_nodes]
        # In this simulation, we assume uniform weighting for simplicity
        aggregated_model = self.aggregator.aggregate_models(edge_models)
        return aggregated_model

    def update_edge_models(self, global_state_dict):
        """
        Distribute global model down to edge nodes.
        """
        self.local_global_model.load_state_dict(global_state_dict)
        for node in self.edge_nodes:
            node.update_model(global_state_dict)
