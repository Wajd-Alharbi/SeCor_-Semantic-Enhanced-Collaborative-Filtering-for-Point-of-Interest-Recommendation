import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

def generate_visualizations(results_file, output_dir):
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    models = list(results.keys())
    
    # 1. Bar Chart for Error Metrics
    df_error = pd.DataFrame({
        'Model': models,
        'MSE': [results[m]['MSE'] for m in models],
        'RMSE': [results[m]['RMSE'] for m in models],
        'MAE': [results[m]['MAE'] for m in models]
    })
    plt.figure(figsize=(12, 6))
    df_melted = df_error.melt(id_vars='Model', var_name='Metric', value_name='Value')
    sns.barplot(data=df_melted, x='Model', y='Value', hue='Metric')
    plt.title('Comparison of Error Metrics across Models')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path / 'error_metrics_comparison.png')
    
    # 2. Bar Chart for Ranking Metrics (K=10)
    df_ranking = pd.DataFrame({
        'Model': models,
        'NDCG@10': [results[m]['NDCG@10'] for m in models],
        'Precision@10': [results[m]['Precision@10'] for m in models],
        'Recall@10': [results[m]['Recall@10'] for m in models]
    })
    plt.figure(figsize=(12, 6))
    df_melted_rank = df_ranking.melt(id_vars='Model', var_name='Metric', value_name='Value')
    sns.barplot(data=df_melted_rank, x='Model', y='Value', hue='Metric')
    plt.title('Comparison of Ranking Metrics (K=10) across Models')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path / 'ranking_metrics_comparison.png')
    
    # 3. Heatmap
    all_metrics = ['MSE', 'RMSE', 'MAE', 'Pearson_Correlation', 'NDCG@10', 'Precision@10', 'Recall@10']
    heatmap_data = [[results[m].get(met, 0) if not np.isnan(results[m].get(met, 0)) else 0 for met in all_metrics] for m in models]
    plt.figure(figsize=(14, 8))
    sns.heatmap(heatmap_data, annot=True, fmt=".3f", xticklabels=all_metrics, yticklabels=models, cmap='YlGnBu')
    plt.title('Comprehensive Model Performance Heatmap')
    plt.tight_layout()
    plt.savefig(output_path / 'performance_heatmap.png')

    print(f"Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    # Update these paths to match your local machine
    results_json = r"C:\Users\HUAWEI\Downloads\CCAI422_Project_Complete\CCAI422_Project\code\results\comparison_results.json"
    output_folder = r"C:\Users\HUAWEI\Downloads\CCAI422_Project_Complete\CCAI422_Project\code\results"
    generate_visualizations(results_json, output_folder)
