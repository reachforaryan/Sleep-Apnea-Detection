import torch
import torch.nn as nn

class FiLMModulation(nn.Module):
    def __init__(self, num_features: int, fused_dim: int):
        super().__init__()
        
        self.fc_gamma = nn.Linear(num_features, fused_dim)
        self.fc_beta = nn.Linear(num_features, fused_dim)
        
    def forward(self, z_fused: torch.Tensor, lifestyle_features: torch.Tensor) -> torch.Tensor:
        gamma = self.fc_gamma(lifestyle_features)
        beta = self.fc_beta(lifestyle_features)
        
        z_modulated = (1 + gamma) * z_fused + beta
        
        return z_modulated
