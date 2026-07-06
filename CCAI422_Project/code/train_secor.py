"""
Training script for Improved SeCor Model
Handles model training, validation, and evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Tuple, Dict, List
from itertools import product
from tqdm import tqdm
import json
from pathlib import Path

from secor_model import ImprovedSeCor, SeCor_Loss, create_secor_model


class POIRecommendationDataset(Dataset):
    """Dataset for POI recommendation"""
    
    def __init__(self, user_ids: np.ndarray, item_ids: np.ndarray, 
                 ratings: np.ndarray, llm_embeddings: Dict,
                 has_interaction: np.ndarray = None):
        """
        Initialize dataset
        
        Args:
            user_ids: Array of user IDs
            item_ids: Array of item IDs
            ratings: Array of ratings/scores
            llm_embeddings: Dictionary mapping item_id to LLM embeddings
            has_interaction: Boolean array indicating interaction history
        """
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.ratings = ratings
        self.llm_embeddings = llm_embeddings
        self.has_interaction = has_interaction
        
    def __len__(self):
        return len(self.user_ids)
    
    def __getitem__(self, idx):
        user_id = self.user_ids[idx]
        item_id = self.item_ids[idx]
        rating = self.ratings[idx]
        
        # Get LLM embedding for item
        llm_emb = self.llm_embeddings.get(item_id, np.zeros((1, 768)))
        llm_emb = torch.FloatTensor(llm_emb)
        
        # Get interaction indicator
        has_int = self.has_interaction[idx] if self.has_interaction is not None else True
        
        return {
            'user_id': torch.LongTensor([user_id]),
            'item_id': torch.LongTensor([item_id]),
            'rating': torch.FloatTensor([rating]),
            'llm_embedding': llm_emb,
            'has_interaction': torch.BoolTensor([has_int])
        }


class SeCor_Trainer:
    """Trainer for SeCor model"""
    
    def __init__(self, model: ImprovedSeCor, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 learning_rate: float = 0.001, weight_decay: float = 1e-5):
        """
        Initialize trainer
        
        Args:
            model: SeCor model
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
        """
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.loss_fn = SeCor_Loss(margin=1.0, alignment_weight=0.1)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc="Training"):
            user_ids = batch['user_id'].squeeze().to(self.device)
            item_ids = batch['item_id'].squeeze().to(self.device)
            ratings = batch['rating'].squeeze().to(self.device)
            llm_embeddings = batch['llm_embedding'].to(self.device)
            has_interaction = batch['has_interaction'].squeeze().to(self.device)
            
            # Forward pass
            scores = self.model(user_ids, item_ids, llm_embeddings, has_interaction)
            
            # For simplicity, use rating as target
            loss = nn.MSELoss()(scores.squeeze(), ratings)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate model
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                user_ids = batch['user_id'].squeeze().to(self.device)
                item_ids = batch['item_id'].squeeze().to(self.device)
                ratings = batch['rating'].squeeze().to(self.device)
                llm_embeddings = batch['llm_embedding'].to(self.device)
                has_interaction = batch['has_interaction'].squeeze().to(self.device)
                
                scores = self.model(user_ids, item_ids, llm_embeddings, has_interaction)
                loss = nn.MSELoss()(scores.squeeze(), ratings)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 50, patience: int = 10) -> Dict:
        """
        Train model with early stopping
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs
            patience: Patience for early stopping
            
        Returns:
            Dictionary with training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate(val_loader)
            print(f"Val Loss: {val_loss:.4f}")
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_model(f"best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': best_val_loss
        }
    
    def save_model(self, path: str):
        """Save model checkpoint"""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


class SeCor_Evaluator:
    """Evaluator for SeCor model"""
    
    def __init__(self, model: ImprovedSeCor, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize evaluator
        
        Args:
            model: SeCor model
            device: Device to evaluate on
        """
        self.model = model.to(device)
        self.device = device
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on test set
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_cold_start = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                user_ids = batch['user_id'].squeeze().to(self.device)
                item_ids = batch['item_id'].squeeze().to(self.device)
                ratings = batch['rating'].squeeze().to(self.device)
                llm_embeddings = batch['llm_embedding'].to(self.device)
                has_interaction = batch['has_interaction'].squeeze().to(self.device)
                
                scores = self.model(user_ids, item_ids, llm_embeddings, has_interaction)
                
                all_predictions.extend(scores.squeeze().cpu().numpy())
                all_targets.extend(ratings.cpu().numpy())
                all_cold_start.extend((~has_interaction).cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_cold_start = np.array(all_cold_start)
        
        # Calculate metrics
        mse = np.mean((all_predictions - all_targets) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(all_predictions - all_targets))
        
        # Separate metrics for cold start and warm items
        if all_cold_start.sum() > 0:
            cold_start_mse = np.mean((all_predictions[all_cold_start] - all_targets[all_cold_start]) ** 2)
            warm_mse = np.mean((all_predictions[~all_cold_start] - all_targets[~all_cold_start]) ** 2)
        else:
            cold_start_mse = 0.0
            warm_mse = mse
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'Cold_Start_MSE': cold_start_mse,
            'Warm_MSE': warm_mse,
            'Num_Samples': len(all_targets),
            'Num_Cold_Start': all_cold_start.sum()
        }
    
    def get_recommendations(self, user_id: int, all_item_ids: np.ndarray,
                           llm_embeddings: Dict, k: int = 10) -> List[Tuple[int, float]]:
        """
        Get top-k recommendations for a user
        
        Args:
            user_id: User ID
            all_item_ids: Array of all item IDs
            llm_embeddings: Dictionary of LLM embeddings
            k: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        self.model.eval()
        
        user_ids = np.full(len(all_item_ids), user_id)
        scores = []
        
        with torch.no_grad():
            for item_id in all_item_ids:
                user_tensor = torch.LongTensor([user_id]).to(self.device)
                item_tensor = torch.LongTensor([item_id]).to(self.device)
                
                llm_emb = llm_embeddings.get(item_id, np.zeros((1, 768)))
                llm_emb = torch.FloatTensor(llm_emb).unsqueeze(0).to(self.device)
                
                score = self.model(user_tensor, item_tensor, llm_emb)
                scores.append(score.squeeze().cpu().item())
        
        # Get top-k
        top_indices = np.argsort(scores)[-k:][::-1]
        recommendations = [(all_item_ids[i], scores[i]) for i in top_indices]
        
        return recommendations


def train_secor_model(train_data: Dict, val_data: Dict, test_data: Dict,
                     num_epochs: int = 50, batch_size: int = 32,
                     output_dir: str = "./models") -> Dict:
    """
    Main function to train SeCor model
    
    Args:
        train_data: Training data dictionary
        val_data: Validation data dictionary
        test_data: Test data dictionary
        num_epochs: Number of training epochs
        batch_size: Batch size
        output_dir: Directory to save models
        
    Returns:
        Dictionary with training results
    """
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Get dimensions
    num_users = len(train_data['user_ids'])
    num_items = len(train_data['item_ids'])
    
    # Create model
    model = create_secor_model(num_users, num_items)
    
    # Create datasets
    train_dataset = POIRecommendationDataset(
        train_data['user_ids'], train_data['item_ids'],
        train_data['ratings'], train_data['llm_embeddings'],
        train_data.get('has_interaction')
    )
    
    val_dataset = POIRecommendationDataset(
        val_data['user_ids'], val_data['item_ids'],
        val_data['ratings'], val_data['llm_embeddings'],
        val_data.get('has_interaction')
    )
    
    test_dataset = POIRecommendationDataset(
        test_data['user_ids'], test_data['item_ids'],
        test_data['ratings'], test_data['llm_embeddings'],
        test_data.get('has_interaction')
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Train model
    trainer = SeCor_Trainer(model)
    training_history = trainer.train(train_loader, val_loader, num_epochs=num_epochs)
    
    # Save model
    trainer.save_model(f"{output_dir}/secor_model.pt")
    
    # Evaluate
    evaluator = SeCor_Evaluator(model)
    test_metrics = evaluator.evaluate(test_loader)
    
    # Save results
    results = {
        'training_history': training_history,
        'test_metrics': test_metrics
    }
    
    with open(f"{output_dir}/results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    return results


if __name__ == "__main__":
    print("SeCor Training Module")
    print("Handles model training, validation, and evaluation")


def tune_secor_model(train_data, val_data, num_users, num_items, device, param_grid):
    best_mse = float('inf')
    best_params = None
    all_tuning_results = []

    keys = list(param_grid.keys())
    for values in product(*param_grid.values()):
        current_params = dict(zip(keys, values))
        print(f"\nStarting tuning for: {current_params}")

        # Model creation with current hyperparameters
        model = create_secor_model(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=current_params["embedding_dim"],
            llm_embedding_dim=768, # Fixed
            hidden_dim=current_params["hidden_dim"],
            dropout=current_params["dropout"]
        )

        # Trainer setup with current hyperparameters
        trainer = SeCor_Trainer(
            model=model,
            device=device,
            learning_rate=current_params["learning_rate"],
            weight_decay=current_params["weight_decay"]
        )

        # DataLoaders
        train_dataset = POIRecommendationDataset(
            train_data["user_ids"],
            train_data["item_ids"],
            train_data["ratings"],
            train_data["llm_embeddings"],
            train_data.get("has_interaction")
        )
        val_dataset = POIRecommendationDataset(
            val_data["user_ids"],
            val_data["item_ids"],
            val_data["ratings"],
            val_data["llm_embeddings"],
            val_data.get("has_interaction")
        )

        train_loader = DataLoader(train_dataset, batch_size=current_params["batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=current_params["batch_size"], shuffle=False)

        # Train model
        training_history = trainer.train(
            train_loader,
            val_loader,
            num_epochs=current_params["num_epochs"],
            patience=current_params["patience"]
        )

        # Evaluate on validation set
        evaluator = SeCor_Evaluator(model, device=device) # Use SeCor_Evaluator for metrics
        val_metrics = evaluator.evaluate(val_loader)

        all_tuning_results.append({
            'params': current_params,
            'metrics': val_metrics
        })

        if val_metrics['MSE'] < best_mse:
            best_mse = val_metrics['MSE']
            best_params = current_params
            print(f"New best MSE: {best_mse:.4f} with params: {best_params}")

    print("\n" + "="*80)
    print("HYPERPARAMETER TUNING COMPLETE")
    print("="*80)
    print(f"Best MSE found: {best_mse:.4f}")
    print(f"Best parameters: {best_params}")

    return best_params, all_tuning_results
