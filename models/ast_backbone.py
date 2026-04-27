import torch
import torch.nn as nn
from transformers import ASTModel

class ASTBackbone(nn.Module):
    def __init__(self, model_name="MIT/ast-finetuned-audioset-10-10-0.448", freeze=True):
        super().__init__()
        
        self.ast = ASTModel.from_pretrained(model_name)
        
        if freeze:
            for param in self.ast.parameters():
                param.requires_grad = False
                
        self.embedding_dim = self.ast.config.hidden_size

    def forward(self, input_values):
        outputs = self.ast(input_values)
        
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        else:
            return outputs.last_hidden_state.mean(dim=1)
