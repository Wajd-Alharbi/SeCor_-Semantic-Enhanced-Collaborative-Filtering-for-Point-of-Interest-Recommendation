"""
Improved SeCor Model for POI Recommendation
Implements Multi-Layer Perceptron alignment and Cold Start handling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import numpy as np


class AttentionAlignment(nn.Module):
    """
    Simplified alignment mechanism (MLP + residual)
    استبدلنا الـ MultiheadAttention مؤقتًا عشان مشاكل الأبعاد
    """
    
    def __init__(self, embedding_dim: int, hidden_dim: int = 256, num_heads: int = 4):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.norm = nn.LayerNorm(embedding_dim)
        
    def forward(self, semantic_repr: torch.Tensor, collab_repr: torch.Tensor) -> torch.Tensor:
        """
        semantic_repr: (batch, seq_len, embed_dim)
        collab_repr:   (batch, embed_dim)
        """
        x = collab_repr
        mlp_out = self.mlp(x)
        aligned = self.norm(mlp_out + x)
        return aligned


class CollaborativeFilteringModule(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 128):
        super().__init__()
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        return user_emb, item_emb


class SemanticModule(nn.Module):
    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection = nn.Linear(embedding_dim, 128)
        
    def forward(self, llm_embeddings: torch.Tensor) -> torch.Tensor:
        return self.projection(llm_embeddings)


class ImprovedSeCor(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 128,
                 llm_embedding_dim: int = 768, hidden_dim: int = 256, 
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        
        self.cf_module = CollaborativeFilteringModule(num_users, num_items, embedding_dim)
        self.semantic_module = SemanticModule(llm_embedding_dim)
        self.alignment = AttentionAlignment(embedding_dim, hidden_dim, num_heads)
        
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        self.cold_start_weight = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor,
                llm_embeddings: torch.Tensor, 
                has_interaction: torch.Tensor = None) -> torch.Tensor:
        
        user_emb, item_emb_cf = self.cf_module(user_ids, item_ids)
        
        semantic_repr = self.semantic_module(llm_embeddings)          # (batch, seq, 128)
        semantic_repr_pooled = semantic_repr.mean(dim=1)              # (batch, 128)
        
        aligned_repr = self.alignment(semantic_repr, item_emb_cf)     # (batch, 128)
        
        if has_interaction is not None:
            if has_interaction.dim() == 0:
                has_interaction = has_interaction.unsqueeze(0)
            elif has_interaction.dim() > 1:
                has_interaction = has_interaction.view(-1)
            
            has_interaction = has_interaction.float().unsqueeze(1)    # (batch, 1)
            
            final_repr = (has_interaction * aligned_repr + 
                         (1 - has_interaction) * semantic_repr_pooled)
        else:
            final_repr = aligned_repr
        
        combined = final_repr + user_emb
        score = self.predictor(combined)
        
        return score
    
    def semantic_only_inference(self, item_ids: torch.Tensor, 
                               llm_embeddings: torch.Tensor) -> torch.Tensor:
        semantic_repr = self.semantic_module(llm_embeddings)
        semantic_repr_pooled = semantic_repr.mean(dim=1)
        score = self.predictor(semantic_repr_pooled)
        return score
    
    def get_item_embeddings(self) -> torch.Tensor:
        return self.cf_module.item_embedding.weight
    
    def get_user_embeddings(self) -> torch.Tensor:
        return self.cf_module.user_embedding.weight


class SeCor_Loss(nn.Module):
    def __init__(self, margin: float = 1.0, alignment_weight: float = 0.1):
        super().__init__()
        self.margin = margin
        self.alignment_weight = alignment_weight
        
    def forward(self, pos_scores: torch.Tensor, neg_scores: torch.Tensor,
                alignment_loss: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        ranking_loss = torch.nn.functional.relu(self.margin - (pos_scores - neg_scores)).mean()
        
        total_loss = ranking_loss
        if alignment_loss is not None:
            total_loss = ranking_loss + self.alignment_weight * alignment_loss
        
        return total_loss


def create_secor_model(num_users: int, num_items: int, 
                      embedding_dim: int = 128, 
                      llm_embedding_dim: int = 768,
                      hidden_dim: int = 256,
                      dropout: float = 0.1) -> ImprovedSeCor:
    
    model = ImprovedSeCor(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim,
        llm_embedding_dim=llm_embedding_dim,
        hidden_dim=hidden_dim,
        num_heads=4,
        dropout=dropout
    )
    
    return model


if __name__ == "__main__":
    print("Improved SeCor Model Module")
    print("Implements MLP alignment and Cold Start handling")
