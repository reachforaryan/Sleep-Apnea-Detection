import torch
import torch.nn as nn

class HierarchicalFusion(nn.Module):
    def __init__(self, acoustic_dim: int, physio_dim: int, fused_dim: int):
        super().__init__()
        
        # Combined dimension
        combined_dim = acoustic_dim + physio_dim
        
        # Gating components
        self.w_g = nn.Linear(combined_dim, fused_dim)
        self.w_f = nn.Linear(combined_dim, fused_dim)
        
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, h_a: torch.Tensor, h_p: torch.Tensor) -> torch.Tensor:
        """
        h_a: Acoustic embedding (batch_size, acoustic_dim)
        h_p: Physiological embedding (batch_size, physio_dim)
        """
        # Concatenate embeddings
        combined = torch.cat([h_a, h_p], dim=-1)
        
        # Apply gating mechanism as per Sleep-HiT paper:
        # Z_fused = sigmoid(W_g[Ha;Hp] + b_g) * tanh(W_f[Ha;Hp] + b_f)
        gate = self.sigmoid(self.w_g(combined))
        feature = self.tanh(self.w_f(combined))
        
        z_fused = gate * feature
        
        return z_fused
