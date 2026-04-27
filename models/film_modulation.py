import torch
import torch.nn as nn

class FiLMModulation(nn.Module):
    def __init__(self, num_features: int, fused_dim: int):
        super().__init__()
        
        # Generates scale (gamma) and shift (beta) based on lifestyle features
        self.fc_gamma = nn.Linear(num_features, fused_dim)
        self.fc_beta = nn.Linear(num_features, fused_dim)
        
    def forward(self, z_fused: torch.Tensor, lifestyle_features: torch.Tensor) -> torch.Tensor:
        """
        z_fused: Output from hierarchical fusion (batch_size, fused_dim)
        lifestyle_features: Lifestyle data vector (batch_size, num_features)
        """
        # Compute scaling and shifting factors
        gamma = self.fc_gamma(lifestyle_features)
        beta = self.fc_beta(lifestyle_features)
        
        # Apply FiLM modulation: z_modulated = (1 + gamma) * z_fused + beta
        z_modulated = (1 + gamma) * z_fused + beta
        
        return z_modulated
