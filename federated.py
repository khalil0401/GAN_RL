import torch
import copy

class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def aggregate_models(self, local_models, weights=None):
        """
        Aggregates local models into the global model using Federated Averaging.
        Equation (4): theta_G = sum(w_k * theta_k)
        """
        if not local_models:
            return

        global_dict = self.global_model.state_dict()
        new_global_dict = copy.deepcopy(global_dict)
        
        # Initialize with zeros
        for key in new_global_dict.keys():
            new_global_dict[key] = torch.zeros_like(new_global_dict[key])
            
        total_weight = 0
        
        # If no weights provided, assume equal weighting based on number of samples (or just count)
        n_models = len(local_models)
        if weights is None:
            weights = [1.0 / n_models] * n_models
            
        # Sum weighted parameters
        for i, local_model in enumerate(local_models):
            local_dict = local_model.state_dict()
            w = weights[i]
            total_weight += w
            
            for key in new_global_dict.keys():
                new_global_dict[key] += w * local_dict[key]
                
        # Normalize if weights don't sum to 1 (conceptually they should, Eq 4 implies w_k is proportional)
        # If w_k are counts n_k, we divide by total N. If w_k are fractions, we are good.
        # Here we assume w is already normalized or we divide by total_weight if needed.
        # For standard FedAvg, w_k = n_k / n_total.
        
        self.global_model.load_state_dict(new_global_dict)
        return self.global_model
