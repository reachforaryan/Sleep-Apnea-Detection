import torch
import torch.nn as nn

class HierarchicalFusion(nn.Module):
    def __init__(self, acoustic_dim: int, physio_dim: int, fused_dim: int):
        super().__init__()
        
        combined_dim = acoustic_dim + physio_dim
        
        self.w_g = nn.Linear(combined_dim, fused_dim)
        self.w_f = nn.Linear(combined_dim, fused_dim)
        
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, h_a: torch.Tensor, h_p: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([h_a, h_p], dim=-1)
        
        gate = self.sigmoid(self.w_g(combined))
        feature = self.tanh(self.w_f(combined))
        
        z_fused = gate * feature
        
        return z_fused
