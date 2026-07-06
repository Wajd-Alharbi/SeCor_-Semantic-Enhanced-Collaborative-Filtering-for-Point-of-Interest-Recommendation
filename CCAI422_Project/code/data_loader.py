"""
Data Loader for Yelp Dataset
Handles downloading, preprocessing, and loading Yelp data for POI recommendation
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict
import pickle

class YelpDataLoader:
    """Load and preprocess Yelp dataset for POI recommendation"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def load_yelp_data(self, business_file: str = None, review_file: str = None, 
                       user_file: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load Yelp JSON files into DataFrames
        
        Args:
            business_file: Path to yelp_academic_dataset_business.json
            review_file: Path to yelp_academic_dataset_review.json
            user_file: Path to yelp_academic_dataset_user.json
            
        Returns:
            Tuple of (business_df, review_df, user_df)
        """
        
        print("Loading Yelp dataset...")
        
        # Load business data
        if business_file and Path(business_file).exists():
            print(f"Loading business data from {business_file}")
            business_df = pd.read_json(business_file, lines=True)
        else:
            print("Business file not found. Using sample data.")
            business_df = pd.DataFrame()
        
        # Load review data
        if review_file and Path(review_file).exists():
            print(f"Loading review data from {review_file}")
            review_df = pd.read_json(review_file, lines=True)
        else:
            print("Review file not found. Using sample data.")
            review_df = pd.DataFrame()
        
        # Load user data
        if user_file and Path(user_file).exists():
            print(f"Loading user data from {user_file}")
            user_df = pd.read_json(user_file, lines=True)
        else:
            print("User file not found. Using sample data.")
            user_df = pd.DataFrame()
        
        return business_df, review_df, user_df
    
    def preprocess_business_data(self, business_df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess business data for POI recommendation
        
        Args:
            business_df: Raw business DataFrame
            
        Returns:
            Processed business DataFrame
        """
        print("Preprocessing business data...")
        
        # Keep only restaurants (POI category)
        if 'categories' in business_df.columns:
            business_df = business_df[
                business_df['categories'].notna() & 
                business_df['categories'].str.contains('Restaurant|Food', case=False, na=False)
            ].copy()
        
        # Handle missing values
        business_df = business_df.fillna({
            'name': 'Unknown',
            'stars': business_df['stars'].mean(),
            'review_count': 0,
            'latitude': business_df['latitude'].mean(),
            'longitude': business_df['longitude'].mean()
        })
        
        # Extract useful features
        if 'attributes' in business_df.columns:
            # Convert attributes from dict to separate columns if needed
            pass
        
        # Select relevant columns
        relevant_cols = ['business_id', 'name', 'stars', 'review_count', 
                        'latitude', 'longitude', 'categories', 'city', 'state']
        available_cols = [col for col in relevant_cols if col in business_df.columns]
        business_df = business_df[available_cols]
        
        print(f"Processed {len(business_df)} businesses")
        return business_df
    
    def preprocess_review_data(self, review_df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess review data for collaborative filtering
        
        Args:
            review_df: Raw review DataFrame
            
        Returns:
            Processed review DataFrame
        """
        print("Preprocessing review data...")
        
        # Keep only relevant columns
        relevant_cols = ['review_id', 'user_id', 'business_id', 'stars', 'text', 'date']
        available_cols = [col for col in relevant_cols if col in review_df.columns]
        review_df = review_df[available_cols].copy()
        
        # Handle missing values
        review_df = review_df.dropna(subset=['user_id', 'business_id'])
        review_df = review_df.fillna({'text': '', 'stars': review_df['stars'].mean()})
        
        print(f"Processed {len(review_df)} reviews")
        return review_df
    
    def create_interaction_matrix(self, review_df: pd.DataFrame, 
                                 business_df: pd.DataFrame) -> Tuple[Dict, Dict, np.ndarray]:
        """
        Create user-item interaction matrix for collaborative filtering
        
        Args:
            review_df: Processed review DataFrame
            business_df: Processed business DataFrame
            
        Returns:
            Tuple of (user_id_map, business_id_map, interaction_matrix)
        """
        print("Creating interaction matrix...")
        
        # Filter reviews to only include businesses in business_df
        valid_business_ids = set(business_df['business_id'].values)
        review_df = review_df[review_df['business_id'].isin(valid_business_ids)].copy()
        
        # Create ID mappings
        unique_users = review_df['user_id'].unique()
        unique_businesses = review_df['business_id'].unique()
        
        user_id_map = {uid: idx for idx, uid in enumerate(unique_users)}
        business_id_map = {bid: idx for idx, bid in enumerate(unique_businesses)}
        
        # Create interaction matrix (sparse representation)
        n_users = len(user_id_map)
        n_items = len(business_id_map)
        
        # Use rating as interaction strength
        interaction_matrix = np.zeros((n_users, n_items))
        
        for _, row in review_df.iterrows():
            user_idx = user_id_map[row['user_id']]
            item_idx = business_id_map[row['business_id']]
            interaction_matrix[user_idx, item_idx] = row['stars']
        
        print(f"Created interaction matrix: {interaction_matrix.shape}")
        print(f"Sparsity: {1 - (np.count_nonzero(interaction_matrix) / interaction_matrix.size):.4f}")
        
        return user_id_map, business_id_map, interaction_matrix
    
    def create_text_features(self, business_df: pd.DataFrame, 
                            review_df: pd.DataFrame) -> Dict[str, str]:
        """
        Create text features for semantic representation
        
        Args:
            business_df: Business DataFrame
            review_df: Review DataFrame
            
        Returns:
            Dictionary mapping business_id to aggregated text
        """
        print("Creating text features...")
        
        text_features = {}
        
        # Aggregate reviews for each business
        business_reviews = review_df.groupby('business_id')['text'].apply(
            lambda x: ' '.join(x.dropna().astype(str))
        ).to_dict()
        
        # Combine business info with reviews
        for _, row in business_df.iterrows():
            bid = row['business_id']
            business_text = f"Business: {row['name']}. "
            
            if 'categories' in row and pd.notna(row['categories']):
                business_text += f"Categories: {row['categories']}. "
            
            if bid in business_reviews:
                business_text += f"Reviews: {business_reviews[bid][:500]}"  # Limit to 500 chars
            
            text_features[bid] = business_text
        
        print(f"Created text features for {len(text_features)} businesses")
        return text_features
    
    def split_data(self, review_df: pd.DataFrame, train_ratio: float = 0.8, 
                   test_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        
        Args:
            review_df: Review DataFrame
            train_ratio: Proportion for training
            test_ratio: Proportion for testing
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        print("Splitting data...")
        
        # Shuffle data
        review_df = review_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        n = len(review_df)
        train_idx = int(n * train_ratio)
        test_idx = int(n * (train_ratio + test_ratio))
        
        train_df = review_df[:train_idx]
        val_df = review_df[train_idx:test_idx]
        test_df = review_df[test_idx:]
        
        print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def save_processed_data(self, data_dict: Dict, output_file: str):
        """Save processed data to pickle file"""
        with open(output_file, 'wb') as f:
            pickle.dump(data_dict, f)
        print(f"Saved processed data to {output_file}")
    
    def load_processed_data(self, input_file: str) -> Dict:
        """Load processed data from pickle file"""
        with open(input_file, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded processed data from {input_file}")
        return data


def prepare_yelp_dataset(business_file: str = None, review_file: str = None, 
                        user_file: str = None, output_dir: str = "./data") -> Dict:
    """
    Main function to prepare Yelp dataset for POI recommendation
    
    Args:
        business_file: Path to business JSON file
        review_file: Path to review JSON file
        user_file: Path to user JSON file
        output_dir: Directory to save processed data
        
    Returns:
        Dictionary containing all processed data
    """
    
    loader = YelpDataLoader(output_dir)
    
    # Load raw data
    business_df, review_df, user_df = loader.load_yelp_data(
        business_file, review_file, user_file
    )
    
    if business_df.empty or review_df.empty:
        print("Warning: Dataset files not found. Please provide valid paths.")
        return {}
    
    # Preprocess data
    business_df = loader.preprocess_business_data(business_df)
    review_df = loader.preprocess_review_data(review_df)
    
    # Create features
    user_id_map, business_id_map, interaction_matrix = loader.create_interaction_matrix(
        review_df, business_df
    )
    text_features = loader.create_text_features(business_df, review_df)
    
    # Split data
    train_df, val_df, test_df = loader.split_data(review_df)
    
    # Prepare output
    processed_data = {
        'business_df': business_df,
        'review_df': review_df,
        'train_df': train_df,
        'val_df': val_df,
        'test_df': test_df,
        'user_id_map': user_id_map,
        'business_id_map': business_id_map,
        'interaction_matrix': interaction_matrix,
        'text_features': text_features
    }
    
    # Save processed data
    output_file = Path(output_dir) / 'processed_yelp_data.pkl'
    loader.save_processed_data(processed_data, str(output_file))
    
    return processed_data


if __name__ == "__main__":
    # Example usage
    print("Yelp Data Loader Module")
    print("This module handles Yelp dataset loading and preprocessing")
