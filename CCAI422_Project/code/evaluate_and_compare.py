"""
Comprehensive Evaluation and Comparison Script
Evaluates SeCor against multiple baselines and generates comparison metrics
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List
from sklearn.metrics import ndcg_score, mean_squared_error, mean_absolute_error
import json
from pathlib import Path

from secor_model import ImprovedSeCor
from baseline_models import (
    CollaborativeFiltering_Baseline,
    SemanticOnly_Baseline,
    HybridBaseline,
    KNN_Baseline,
    PopularityBaseline,
    ContentBased_Baseline
)


class ComprehensiveEvaluator:
    """Comprehensive evaluation of recommendation models"""

    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.results = {}

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------
    def compute_metrics(self, predictions: np.ndarray, targets: np.ndarray,
                        k_values: List[int] = [5, 10, 20]) -> Dict[str, float]:

        metrics = {}

        metrics['MSE'] = mean_squared_error(targets, predictions)
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        metrics['MAE'] = mean_absolute_error(targets, predictions)
        metrics['Pearson_Correlation'] = np.corrcoef(predictions, targets)[0, 1]

        relevant = (targets >= 4).astype(int)

        for k in k_values:
            top_k = np.argsort(predictions)[-k:][::-1]
            top_rel = relevant[top_k].sum()

            metrics[f'Precision@{k}'] = top_rel / k if k > 0 else 0
            total_rel = relevant.sum()
            metrics[f'Recall@{k}'] = top_rel / total_rel if total_rel > 0 else 0

            if total_rel > 0:
                metrics[f'NDCG@{k}'] = ndcg_score([relevant], [predictions], k=k)

        return metrics

    # ---------------------------------------------------------
    # COLD START
    # ---------------------------------------------------------
    def evaluate_cold_start_performance(self, predictions, targets, cold_mask):
        metrics = {}

        if cold_mask.sum() > 0:
            cp = predictions[cold_mask]
            ct = targets[cold_mask]
            metrics['Cold_Start_MSE'] = mean_squared_error(ct, cp)
            metrics['Cold_Start_RMSE'] = np.sqrt(metrics['Cold_Start_MSE'])
            metrics['Cold_Start_MAE'] = mean_absolute_error(ct, cp)
            metrics['Num_Cold_Start_Items'] = cold_mask.sum()

        warm_mask = ~cold_mask
        if warm_mask.sum() > 0:
            wp = predictions[warm_mask]
            wt = targets[warm_mask]
            metrics['Warm_MSE'] = mean_squared_error(wt, wp)
            metrics['Warm_RMSE'] = np.sqrt(metrics['Warm_MSE'])
            metrics['Warm_MAE'] = mean_absolute_error(wt, wp)
            metrics['Num_Warm_Items'] = warm_mask.sum()

        return metrics

    # ---------------------------------------------------------
    # MODEL EVALUATION
    # ---------------------------------------------------------
    def evaluate_model(self, model, test_data, model_name='Model'):

        if isinstance(model, nn.Module):
            model.eval()

        predictions = []
        targets = []

        with torch.no_grad():
            for i in range(len(test_data['user_ids'])):

                user_id = torch.LongTensor([test_data['user_ids'][i]]).to(self.device)
                item_id = torch.LongTensor([test_data['item_ids'][i]]).to(self.device)
                target = test_data['ratings'][i]

                item_idx = int(test_data['item_ids'][i])

                # -------------------------------
                # 🔥 Fallback Embedding Fix
                # -------------------------------
                llm_embeddings = test_data['llm_embeddings']

                if item_idx in llm_embeddings:
                    llm_np = llm_embeddings[item_idx]
                else:
                    # Cold-start fallback embedding
                    llm_np = np.random.randn(5, 768).astype(np.float32)

                llm_emb = torch.FloatTensor(llm_np).unsqueeze(0).to(self.device)

                # SeCor
                if isinstance(model, ImprovedSeCor):
                    has_int = test_data.get('has_interaction', [True] * len(test_data['user_ids']))[i]
                    pred = model(user_id, item_id, llm_emb,
                                 torch.BoolTensor([has_int]).to(self.device))

                # Semantic baseline
                elif isinstance(model, SemanticOnly_Baseline):
                    pred = model(user_id, item_id, llm_emb)

                # Hybrid baseline
                elif isinstance(model, HybridBaseline):
                    pred = model(user_id, item_id, llm_emb)

                # KNN
                elif isinstance(model, KNN_Baseline):
                    pred = torch.tensor([[model.predict(int(user_id), int(item_id))]])

                # Popularity
                elif isinstance(model, PopularityBaseline):
                    pred = torch.tensor([[model.predict(int(user_id), int(item_id))]])

                # Content-based
                elif isinstance(model, ContentBased_Baseline):
                    pred = torch.tensor([[model.predict(int(user_id), int(item_id))]])

                # CF baseline
                else:
                    pred = model(user_id, item_id)

                predictions.append(pred.squeeze().cpu().item())
                targets.append(target)

        predictions = np.array(predictions)
        targets = np.array(targets)

        metrics = self.compute_metrics(predictions, targets)

        if 'has_interaction' in test_data:
            cold_mask = ~np.array(test_data['has_interaction'])
            metrics.update(self.evaluate_cold_start_performance(predictions, targets, cold_mask))

        self.results[model_name] = metrics
        return metrics

    # ---------------------------------------------------------
    # COMPARE MODELS
    # ---------------------------------------------------------
    def compare_models(self, models, test_data, output_file=None):

        print("\n" + "="*80)
        print("MODEL COMPARISON RESULTS")
        print("="*80)

        for name, model in models.items():
            print(f"\nEvaluating {name}...")
            metrics = self.evaluate_model(model, test_data, name)

            print(f"\n{name} Metrics:")
            for m, v in metrics.items():
                if isinstance(v, float):
                    print(f"  {m}: {v:.4f}")
                else:
                    print(f"  {m}: {v}")

        if output_file:

            import numpy as np

            def _convert(o):
                if isinstance(o, (np.integer, np.int32, np.int64)):
                    return int(o)
                if isinstance(o, (np.floating, np.float32, np.float64)):
                    return float(o)
                return o

            with open(output_file, "w") as f:
                json.dump(self.results, f, indent=2, default=_convert)

        return self.results

    # ---------------------------------------------------------
    # REPORT
    # ---------------------------------------------------------
    def generate_report(self, output_file=None):

        report = "\n" + "="*80 + "\n"
        report += "COMPREHENSIVE EVALUATION REPORT\n"
        report += "="*80 + "\n\n"

        for name, metrics in self.results.items():
            report += f"\n{name}:\n"
            for m, v in metrics.items():
                if isinstance(v, float):
                    report += f"  {m}: {v:.4f}\n"
                else:
                    report += f"  {m}: {v}\n"

        if output_file:
            with open(output_file, "w") as f:
                f.write(report)

        return report


# ---------------------------------------------------------
# RUNNER
# ---------------------------------------------------------
def run_comprehensive_evaluation(secor_model, baselines, test_data, output_dir="./results"):

    Path(output_dir).mkdir(exist_ok=True)

    evaluator = ComprehensiveEvaluator()

    all_models = {'SeCor': secor_model}
    all_models.update(baselines)

    results = evaluator.compare_models(
        all_models,
        test_data,
        output_file=f"{output_dir}/comparison_results.json"
    )

    evaluator.generate_report(output_file=f"{output_dir}/evaluation_report.txt")

    return results


if __name__ == "__main__":
    print("Evaluation and Comparison Module")
    print("Comprehensive evaluation of recommendation models")
