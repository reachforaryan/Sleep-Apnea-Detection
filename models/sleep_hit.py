import torch
import torch.nn as nn
from .ast_backbone import ASTBackbone
from .hierarchical_fusion import HierarchicalFusion
from .film_modulation import FiLMModulation

class SleepHiT(nn.Module):
    def __init__(self, 
                 physio_input_dim=2, # HR and SpO2 channels
                 physio_hidden_dim=128,
                 num_lifestyle_features=2,
                 fused_dim=256,
                 num_classes=2,
                 freeze_ast=True):
        super().__init__()
        
        # 1. Acoustic Backbone
        self.ast_backbone = ASTBackbone(freeze=freeze_ast)
        acoustic_dim = self.ast_backbone.embedding_dim
        
        # 2. Physiological Encoder (simple CNN/RNN for time-series)
        # Using a 1D CNN to process the 30-second macro-windows
        self.physio_encoder = nn.Sequential(
            nn.Conv1d(physio_input_dim, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, physio_hidden_dim),
            nn.ReLU()
        )
        
        # 3. Hierarchical Cross-modal Fusion
        self.fusion = HierarchicalFusion(acoustic_dim=acoustic_dim, 
                                         physio_dim=physio_hidden_dim, 
                                         fused_dim=fused_dim)
        
        # 4. Lifestyle Modulation (FiLM)
        self.film = FiLMModulation(num_features=num_lifestyle_features, 
                                   fused_dim=fused_dim)
        
        # 5. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, audio_spec: torch.Tensor, physio_signals: torch.Tensor, lifestyle_features: torch.Tensor):
        """
        audio_spec: (batch_size, time_steps, freq_bins)
        physio_signals: (batch_size, num_channels, sequence_length)
        lifestyle_features: (batch_size, num_features)
        """
        # Encode audio
        h_a = self.ast_backbone(audio_spec)
        
        # Encode physio
        h_p = self.physio_encoder(physio_signals)
        
        # Fuse
        z_fused = self.fusion(h_a, h_p)
        
        # Modulate
        z_mod = self.film(z_fused, lifestyle_features)
        
        # Classify
        logits = self.classifier(z_mod)
        
        return logits
