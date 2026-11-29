import torch
import torch.nn as nn
import math

class PositionalEncodingsFixed(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
    def forward(self, batch_size, height, width, device):
        """
        Creates fixed positional encodings for a grid of (height, width) size.
        
        Args:
            batch_size: Number of samples in batch
            height: Height of the feature map
            width: Width of the feature map
            device: Device to put the tensors on
        """
        pe_h = torch.zeros(height, self.d_model)
        pe_w = torch.zeros(width, self.d_model)
        
        position_h = torch.arange(0, height, dtype=torch.float).unsqueeze(1)
        position_w = torch.arange(0, width, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        
        pe_h[:, 0::2] = torch.sin(position_h * div_term)
        pe_h[:, 1::2] = torch.cos(position_h * div_term)
        
        pe_w[:, 0::2] = torch.sin(position_w * div_term)
        pe_w[:, 1::2] = torch.cos(position_w * div_term)
        
        pe = torch.zeros(batch_size, height, width, self.d_model)
        pe = pe.to(device)
        pe += pe_h.unsqueeze(1).to(device)
        pe += pe_w.unsqueeze(0).to(device)
        
        return pe

# Alternative simpler version if needed:
"""
class PositionalEncodingsFixed(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
    def forward(self, batch_size, height, width, device):
        pos_h = torch.arange(height, device=device).unsqueeze(1).float()
        pos_w = torch.arange(width, device=device).unsqueeze(1).float()
        
        h_emb = pos_h / height
        w_emb = pos_w / width
        
        # Combine height and width embeddings
        pos_emb = torch.cat([
            h_emb.unsqueeze(1).expand(-1, width, -1),
            w_emb.unsqueeze(0).expand(height, -1, -1)
        ], dim=-1)
        
        # Project to d_model dimensions
        pos_emb = nn.Linear(2, self.d_model, device=device)(pos_emb)
        
        # Expand for batch size
        pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        return pos_emb
"""