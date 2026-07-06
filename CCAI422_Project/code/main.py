#!/usr/bin/env python3
"""
Main Execution Script for SeCor POI Recommendation Project
Orchestrates data loading, model training, and evaluation
"""

import sys
import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import YelpDataLoader, prepare_yelp_dataset
from text_preprocessor import YelpTextPreprocessor, preprocess_yelp_reviews
from secor_model import create_secor_model
from train_secor import SeCor_Trainer, SeCor_Evaluator, train_secor_model, POIRecommendationDataset, tune_secor_model
from itertools import product
from baseline_models import create_baseline_models
from evaluate_and_compare import ComprehensiveEvaluator, run_comprehensive_evaluation

class ProjectPipeline:
    """Main pipeline for the SeCor POI recommendation project"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.data_dir = Path(config.get('data_dir', './data'))
        self.model_dir = Path(config.get('model_dir', './models'))
        self.results_dir = Path(config.get('results_dir', './results'))
        
        self.data_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
        self.results_dir.mkdir(exist_ok=True)
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
    
    def load_and_preprocess_data(self, business_file: str = None, review_file: str = None) -> Dict:
        print("\n" + "="*80)
        print("PHASE 1: DATA LOADING AND PREPROCESSING")
        print("="*80)
        
        loader = YelpDataLoader(str(self.data_dir))

        business_df, review_df, _ = loader.load_yelp_data(business_file, review_file)
        
        if business_df.empty or review_df.empty:
            print("\nERROR: Yelp dataset files not found!")
            print("Please ensure the files exist in: ./data/")
            raise FileNotFoundError("Yelp dataset missing.")

        business_df = loader.preprocess_business_data(business_df)
        review_df = loader.preprocess_review_data(review_df)
        
        user_id_map, business_id_map, interaction_matrix = loader.create_interaction_matrix(
            review_df, business_df
        )
        text_features = loader.create_text_features(business_df, review_df)
        
        train_df, val_df, test_df = loader.split_data(review_df)
        
        print("\nPreprocessing text features...")
        semantic_features = preprocess_yelp_reviews(
            business_df, review_df,
            output_file=str(self.data_dir / 'semantic_features.pkl')
        )
        
        print("Creating LLM embeddings (simulated)...")
        llm_embeddings = self._create_llm_embeddings(semantic_features)
        
        processed_data = {
            'business_df': business_df,
            'review_df': review_df,
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df,
            'user_id_map': user_id_map,
            'business_id_map': business_id_map,
            'interaction_matrix': interaction_matrix,
            'text_features': text_features,
            'semantic_features': semantic_features,
            'llm_embeddings': llm_embeddings
        }
        
        print("\nData preprocessing complete!")
        print(f"  Businesses: {len(business_df)}")
        print(f"  Reviews: {len(review_df)}")
        print(f"  Users: {len(user_id_map)}")
        print(f"  Train/Val/Test split: {len(train_df)}/{len(val_df)}/{len(test_df)}")
        
        return processed_data
    
    def tune_hyperparameters(self, training_data: Dict, param_grid: Dict) -> Dict:
        print("\n" + "="*80)
        print("PHASE 2: HYPERPARAMETER TUNING")
        print("="*80)

        all_user_ids = np.concatenate([
            training_data["train"]["user_ids"],
            training_data["val"]["user_ids"],
            training_data["test"]["user_ids"],
        ])
        all_item_ids = np.concatenate([
            training_data["train"]["item_ids"],
            training_data["val"]["item_ids"],
            training_data["test"]["item_ids"],
        ])

        num_users = int(all_user_ids.max()) + 1
        num_items = int(all_item_ids.max()) + 1


        best_params, all_tuning_results = tune_secor_model(
            training_data["train"],
            training_data["val"],
            num_users,
            num_items,
            self.device,
            param_grid
        )

        with open(self.results_dir / 'hyperparameter_tuning_results.json', 'w') as f:
            json.dump(all_tuning_results, f, indent=4, default=lambda o: float(o))
        print(f"All tuning results saved to {self.results_dir / 'hyperparameter_tuning_results.json'}")

        return best_params

    def _create_llm_embeddings(self, semantic_features: Dict) -> Dict:
        llm_embeddings = {}
        
        for item_id, features in semantic_features.items():
            embedding = np.random.randn(5, 768).astype(np.float32)
            llm_embeddings[item_id] = embedding
        
        return llm_embeddings
    
    def prepare_training_data(self, processed_data: Dict) -> Dict:
        train_data = processed_data['train_df'].to_dict('records')
        val_data = processed_data['val_df'].to_dict('records')
        test_data = processed_data['test_df'].to_dict('records')

        user_map = processed_data['user_id_map']
        item_map = processed_data['business_id_map']

        def safe_get(mapping, key):
            if key not in mapping:
                mapping[key] = len(mapping)
            return mapping[key]

        def prepare_split(data):
            return {
                'user_ids': np.array([safe_get(user_map, d['user_id']) for d in data]),
                'item_ids': np.array([safe_get(item_map, d['business_id']) for d in data]),
                'ratings': np.array([d['stars'] for d in data]),
                'llm_embeddings': processed_data['llm_embeddings'],
                'has_interaction': np.ones(len(data), dtype=bool)
            }

        return {
            'train': prepare_split(train_data),
            'val': prepare_split(val_data),
            'test': prepare_split(test_data)
        }

    def train_models(self, training_data: Dict, best_params: Dict) -> Dict:
        print("\n" + "="*80)
        print("PHASE 2: MODEL TRAINING")
        print("="*80)

        all_user_ids = np.concatenate([
            training_data['train']['user_ids'],
            training_data['val']['user_ids'],
            training_data['test']['user_ids'],
        ])
        all_item_ids = np.concatenate([
            training_data['train']['item_ids'],
            training_data['val']['item_ids'],
            training_data['test']['item_ids'],
        ])

        num_users = int(all_user_ids.max()) + 1
        num_items = int(all_item_ids.max()) + 1
        
        print(f"\nTraining SeCor model...")
        print(f"  Users: {num_users}")
        print(f"  Items: {num_items}")
        
        secor_model = create_secor_model(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=best_params["embedding_dim"],
            llm_embedding_dim=768,
            hidden_dim=best_params["hidden_dim"],
            dropout=best_params["dropout"]
        )
        trainer = SeCor_Trainer(
            model=secor_model,
            device=self.device,
            learning_rate=best_params["learning_rate"],
            weight_decay=best_params["weight_decay"]
        )
        
        from torch.utils.data import DataLoader
        train_dataset = POIRecommendationDataset(
            training_data['train']['user_ids'],
            training_data['train']['item_ids'],
            training_data['train']['ratings'],
            training_data['train']['llm_embeddings'],
            training_data['train'].get('has_interaction')
        )
        val_dataset = POIRecommendationDataset(
            training_data['val']['user_ids'],
            training_data['val']['item_ids'],
            training_data['val']['ratings'],
            training_data['val']['llm_embeddings'],
            training_data['val'].get('has_interaction')
        )
        
        train_loader = DataLoader(train_dataset, batch_size=best_params["batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=best_params["batch_size"], shuffle=False)
        
        training_history = trainer.train(
            train_loader,
            val_loader,
            num_epochs=best_params["num_epochs"],
            patience=best_params["patience"]
        )
        trainer.save_model(str(self.model_dir / 'secor_model.pt'))
        
        print("\nCreating baseline models...")
        baselines = create_baseline_models(num_users, num_items)
        
        return {
            'secor': secor_model,
            'baselines': baselines,
            'training_history': training_history
        }
    
    def evaluate_models(self, models: Dict, training_data: Dict) -> Dict:
        print("\n" + "="*80)
        print("PHASE 3: MODEL EVALUATION AND COMPARISON")
        print("="*80)
        
        secor_model = models['secor']
        baselines = models['baselines']
        
        test_data = training_data['test']
        
        evaluator = ComprehensiveEvaluator(device=self.device)
        
        all_models = {'SeCor': secor_model}
        all_models.update(baselines)
        
        results = evaluator.compare_models(
            all_models,
            test_data,
            output_file=str(self.results_dir / 'comparison_results.json')
        )
        
        report = evaluator.generate_report(
            output_file=str(self.results_dir / 'evaluation_report.txt')
        )
        
        return {
            'results': results,
            'report': report,
            'evaluator': evaluator
        }

    def run_pipeline(self, business_file: str = None, review_file: str = None, param_grid: Dict = None):
        print("\n" + "#"*80)
        print("# SECOR POI RECOMMENDATION PROJECT - COMPLETE PIPELINE")
        print("#"*80)
        
        processed_data = self.load_and_preprocess_data(business_file, review_file)
        
        training_data = self.prepare_training_data(processed_data)
        
        best_params = self.tune_hyperparameters(training_data, param_grid)

        models = self.train_models(training_data, best_params)
        
        evaluation = self.evaluate_models(models, training_data)
        
        print("\n" + "#"*80)
        print("# PIPELINE COMPLETE")
        print("#"*80)
        print(f"\nResults saved to: {self.results_dir}")
        print(f"Models saved to: {self.model_dir}")
        
        return {
            'processed_data': processed_data,
            'training_data': training_data,
            'models': models,
            'evaluation': evaluation
        }

    @staticmethod
    def main():
        config = {
            'data_dir': './data',
            'model_dir': './models',
            'results_dir': './results'
        }
        
        pipeline = ProjectPipeline(config)
        
        param_grid = {
            'embedding_dim': [128],   # ← فقط 128
            'hidden_dim': [128, 256],
            'dropout': [0.0, 0.1],
            'learning_rate': [0.001, 0.0005],
            'weight_decay': [1e-5],
            'num_epochs': [10],
            'batch_size': [32],
            'patience': [3]
        }

        results = pipeline.run_pipeline(
            business_file="C:/Users/HUAWEI/Downloads/CCAI422_Project_Complete/CCAI422_Project/code/data/yelp_academic_dataset_business.json",
            review_file="C:/Users/HUAWEI/Downloads/CCAI422_Project_Complete/CCAI422_Project/code/data/review_small.json",
            param_grid=param_grid
        )
        
        return results


if __name__ == "__main__":
    ProjectPipeline.main()
