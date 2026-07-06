"""
Baseline Models for POI Recommendation
Implements various baseline methods for comparison with SeCor
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, List
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


class CollaborativeFiltering_Baseline(nn.Module):
    """Matrix Factorization based Collaborative Filtering"""
    
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 128):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        scores = (user_emb * item_emb).sum(dim=1, keepdim=True)
        return scores


class SemanticOnly_Baseline(nn.Module):
    """Semantic-only baseline using LLM embeddings"""
    
    def __init__(self, embedding_dim: int = 768):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, 128)
        self.predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, user_ids, item_ids, llm_embeddings):
        """
        llm_embeddings قد يكون:
        - dict[item_id] → numpy array
        - أو tensor جاهز من evaluator
        """

        # الحالة 1: evaluator يرسل tensor جاهز
        if isinstance(llm_embeddings, torch.Tensor):
            batch_embeddings = llm_embeddings.to(torch.float32)

        # الحالة 2: baseline_models يستخدم dict
        else:
            batch_embeddings = []
            for item in item_ids.cpu().numpy():
                batch_embeddings.append(llm_embeddings[int(item)])
            batch_embeddings = torch.tensor(batch_embeddings, dtype=torch.float32)

        pooled = batch_embeddings.mean(dim=1)
        projected = self.projection(pooled)
        scores = self.predictor(projected)

        return scores.unsqueeze(1)


class HybridBaseline(nn.Module):
    """Simple hybrid baseline combining CF and semantic features"""
    
    def __init__(self, num_users: int, num_items: int, 
                 embedding_dim: int = 128, llm_embedding_dim: int = 768):
        super().__init__()
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        self.semantic_projection = nn.Linear(llm_embedding_dim, embedding_dim)
        
        self.fusion = nn.Linear(embedding_dim * 2, 1)
        
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor,
                llm_embeddings: torch.Tensor) -> torch.Tensor:
        
        user_emb = self.user_embedding(user_ids)
        item_emb_cf = self.item_embedding(item_ids)
        cf_features = user_emb * item_emb_cf
        
        semantic_pooled = llm_embeddings.mean(dim=1)
        semantic_features = self.semantic_projection(semantic_pooled)
        
        combined = torch.cat([cf_features, semantic_features], dim=1)
        scores = self.fusion(combined)
        
        return scores


class KNN_Baseline:
    """K-Nearest Neighbors baseline"""
    
    def __init__(self, k: int = 10):
        self.k = k
        self.user_item_matrix = None
        self.user_similarity = None
    
    def fit(self, interaction_matrix: np.ndarray):
        self.user_item_matrix = interaction_matrix
        self.user_similarity = cosine_similarity(interaction_matrix)
        np.fill_diagonal(self.user_similarity, 0)
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating safely even if not fitted.
        """
        if self.user_item_matrix is None or self.user_similarity is None:
            return 0.0
        
        similarities = self.user_similarity[user_id]
        nearest_neighbors = np.argsort(similarities)[-self.k:][::-1]
        
        neighbor_ratings = []
        neighbor_similarities = []
        
        for neighbor_id in nearest_neighbors:
            rating = self.user_item_matrix[neighbor_id, item_id]
            if rating > 0:
                neighbor_ratings.append(rating)
                neighbor_similarities.append(similarities[neighbor_id])
        
        if not neighbor_ratings:
            return float(self.user_item_matrix.mean())
        
        neighbor_ratings = np.array(neighbor_ratings)
        neighbor_similarities = np.array(neighbor_similarities)
        
        neighbor_similarities = (neighbor_similarities - neighbor_similarities.min()) / \
                              (neighbor_similarities.max() - neighbor_similarities.min() + 1e-10)
        
        weighted_rating = np.average(neighbor_ratings, weights=neighbor_similarities)
        
        return float(weighted_rating)


class PopularityBaseline:
    """Popularity-based baseline"""
    
    def __init__(self):
        self.item_popularity = None
        self.global_mean = None
    
    def fit(self, interaction_matrix: np.ndarray):
        self.item_popularity = np.mean(interaction_matrix, axis=0)
        self.global_mean = np.mean(interaction_matrix)
    
    def predict(self, user_id: int, item_id: int) -> float:
        if self.item_popularity is None:
            return 0.0
        return float(self.item_popularity[item_id])


class ContentBased_Baseline:
    """Content-based baseline using semantic similarity"""
    
    def __init__(self):
        self.item_features = None
        self.user_profiles = None
    
    def fit(self, item_features: Dict[int, np.ndarray], 
            interaction_matrix: np.ndarray):
        
        self.item_features = item_features
        self.user_profiles = {}
        
        for user_id in range(interaction_matrix.shape[0]):
            liked_items = np.where(interaction_matrix[user_id] > 0)[0]
            
            if len(liked_items) > 0:
                profile = np.zeros_like(next(iter(item_features.values())))
                for item_id in liked_items:
                    if item_id in item_features:
                        profile += item_features[item_id]
                profile /= len(liked_items)
                self.user_profiles[user_id] = profile
    
    def predict(self, user_id: int, item_id: int) -> float:
        if self.user_profiles is None or self.item_features is None:
            return 0.0
        
        if user_id not in self.user_profiles or item_id not in self.item_features:
            return 0.0
        
        user_profile = self.user_profiles[user_id]
        item_feature = self.item_features[item_id]
        
        similarity = np.dot(user_profile, item_feature) / \
                   (np.linalg.norm(user_profile) * np.linalg.norm(item_feature) + 1e-10)
        
        return float((similarity + 1) / 2 * 4 + 1)


def create_baseline_models(num_users: int, num_items: int) -> Dict:
    baselines = {
        'CF': CollaborativeFiltering_Baseline(num_users, num_items),
        'Semantic': SemanticOnly_Baseline(),
        'Hybrid': HybridBaseline(num_users, num_items),
        'KNN': KNN_Baseline(k=10),
        'Popularity': PopularityBaseline(),
        'ContentBased': ContentBased_Baseline()
    }
    
    return baselines


if __name__ == "__main__":
    print("Baseline Models Module")
    print("Implements various baseline methods for comparison")
