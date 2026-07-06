# SeCor: Semantic-Enhanced Collaborative Filtering for Point-of-Interest Recommendation

## 1. Introduction

This project presents **SeCor**, a novel recommendation system designed for Point-of-Interest (POI) recommendation. SeCor integrates collaborative filtering (CF) with semantic information derived from large language models (LLMs) to enhance recommendation accuracy, particularly addressing the challenging cold-start problem for new items or users. The system is built using PyTorch and leverages advanced techniques for data processing, model training, and comprehensive evaluation.

## 2. Features

-   **Data Loading and Preprocessing**: Efficient handling and preparation of Yelp academic dataset, including business and review data.
-   **Text Feature Extraction**: Utilizes LLM embeddings to capture rich semantic features from review texts.
-   **Hybrid Model Architecture**: Combines a Collaborative Filtering Module with a Semantic Module and an Attention Alignment mechanism to effectively blend user-item interaction data with semantic representations.
-   **Cold-Start Handling**: Incorporates a mechanism to provide robust recommendations even for items with limited interaction history.
-   **Hyperparameter Tuning**: Supports systematic tuning of model parameters to optimize performance.
-   **Comprehensive Evaluation**: Evaluates the SeCor model against various baseline models using a suite of metrics, including Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), Pearson Correlation, Precision@K, Recall@K, and Normalized Discounted Cumulative Gain (NDCG@K).
-   **Exploratory Data Analysis (EDA)**: Provides scripts for visualizing key characteristics of the dataset.

## 3. Installation

To set up the project environment, follow these steps:

1.  **Clone the repository** (if applicable, otherwise assume files are already in `/home/ubuntu/CCAI422_Project`):
    ```bash
    git clone <repository_url>
    cd CCAI422_Project
    ```

2.  **Create a Python virtual environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 4. Project Structure

The project is organized as follows:

```
CCAI422_Project/
├── code/
│   ├── __pycache__/
│   ├── baseline_models.py          # Implementations of various baseline recommendation models.
│   ├── best_model.pt               # Placeholder for the best trained model.
│   ├── data/                       # Directory for raw and processed data files.
│   │   ├── review_small.json       # Sample Yelp review data.
│   │   ├── semantic_features.pkl   # Precomputed semantic features.
│   │   └── yelp_academic_dataset_business.json # Sample Yelp business data.
│   ├── data_loader.py              # Handles loading, preprocessing, and splitting of Yelp data.
│   ├── eda_analysis.py             # Scripts for Exploratory Data Analysis.
│   ├── evaluate_and_compare.py     # Contains logic for model evaluation and comparison.
│   ├── main.py                     # Main script to orchestrate the entire pipeline.
│   ├── models/                     # Directory for trained models.
│   │   └── secor_model.pt          # Saved SeCor model.
│   ├── prepare_small_yelp.py       # Script to prepare smaller subsets of Yelp data.
│   ├── results/                    # Directory for evaluation results, plots, and reports.
│   │   ├── comparison_results.json # JSON file with model comparison metrics.
│   │   ├── eda/                    # EDA plots.
│   │   │   ├── 1_rating_distribution.png
│   │   │   └── 2_top_categories.png
│   │   ├── error_metrics_comparison.png # Plot comparing error metrics.
│   │   ├── evaluation_report.txt   # Detailed evaluation report.
│   │   ├── hyperparameter_tuning_results.json # Results from hyperparameter tuning.
│   │   ├── performance_heatmap.png # Heatmap of model performance.
│   │   ├── ranking_metrics_comparison.png # Plot comparing ranking metrics.
│   │   └── result.py               # Script to process and visualize results.
│   ├── secor_model.py              # Core implementation of the SeCor model.
│   ├── text_preprocessor.py        # Handles text preprocessing and LLM embedding generation.
│   └── train_secor.py              # Script for training the SeCor model.
└── requirements.txt                # List of Python dependencies.
```

## 5. Usage

To run the full SeCor recommendation pipeline, execute the `main.py` script:

```bash
python code/main.py
```

The `main.py` script orchestrates the following phases:

1.  **Data Loading and Preprocessing**: Loads Yelp business and review data, preprocesses it, and generates semantic features and LLM embeddings.
2.  **Hyperparameter Tuning**: Tunes the SeCor model using a predefined parameter grid.
3.  **Model Training**: Trains the SeCor model with the best hyperparameters and also initializes various baseline models.
4.  **Model Evaluation and Comparison**: Evaluates SeCor and baseline models on a test set and generates a comprehensive report and comparison plots.

### 5.1. Exploratory Data Analysis (EDA)

To perform exploratory data analysis and generate visualizations, you can run the `eda_analysis.py` script:

```bash
python code/eda_analysis.py
```

This will generate several plots illustrating data distributions and characteristics, saved in the `results/eda/` directory.

## 6. SeCor Model Architecture

The `ImprovedSeCor` model (`secor_model.py`) is designed with three main components:

-   **Collaborative Filtering Module (`CollaborativeFilteringModule`)**: Learns latent representations (embeddings) for users and items based on their historical interactions. This module captures traditional collaborative patterns.

-   **Semantic Module (`SemanticModule`)**: Processes LLM embeddings of item descriptions or reviews to extract semantic representations. This helps in understanding the intrinsic properties of items.

-   **Attention Alignment (`AttentionAlignment`)**: A simplified alignment mechanism (MLP + residual connection) that aligns the semantic representations with the collaborative filtering embeddings. This module is crucial for integrating the two distinct types of information and is particularly beneficial for cold-start scenarios where collaborative data is sparse.

The model also includes a `cold_start_weight` parameter and logic within the `forward` pass to dynamically adjust the influence of semantic information based on the availability of interaction data, thus effectively handling cold-start items.

## 7. Evaluation Metrics

The `evaluate_and_compare.py` script computes a range of metrics to assess model performance:

### 7.1. Error Metrics

-   **Mean Squared Error (MSE)**: Measures the average of the squares of the errors.
-   **Root Mean Squared Error (RMSE)**: The square root of the MSE, providing an interpretable scale.
-   **Mean Absolute Error (MAE)**: Measures the average magnitude of the errors.
-   **Pearson Correlation**: Measures the linear correlation between predicted and actual ratings.

### 7.2. Ranking Metrics

-   **Precision@K**: The proportion of recommended items in the top-K list that are relevant.
-   **Recall@K**: The proportion of relevant items found in the top-K recommendations.
-   **Normalized Discounted Cumulative Gain (NDCG@K)**: Measures the usefulness, or gain, of a document based on its position in the result list.

### 7.3. Cold-Start Performance

Specific metrics (Cold-Start MSE, RMSE, MAE) are calculated for items with limited historical interactions, providing insights into the model's effectiveness in cold-start scenarios.

## 8. Data

The project utilizes a subset of the Yelp academic dataset. The `code/data/` directory is expected to contain:

-   `yelp_academic_dataset_business.json`: Contains business information.
-   `review_small.json`: Contains user reviews and ratings.

These files are processed by `data_loader.py` and `text_preprocessor.py` to generate the necessary features for the recommendation models.

## 9. Results

All generated plots, evaluation reports, and hyperparameter tuning results are saved in the `results/` directory. Key outputs include:

-   `comparison_results.json`: A JSON file detailing the performance metrics of all evaluated models.
-   `evaluation_report.txt`: A human-readable report summarizing the evaluation findings.
-   Various PNG image files (`.png`) for visualizing data distributions, model performance comparisons, and ranking metrics.

## 10. Contributing

Contributions to this project are welcome. Please ensure that any pull requests adhere to the existing code style and include appropriate tests.

## 11. License

This project is licensed under the MIT License. See the `LICENSE` file for details. (Note: A `LICENSE` file is not provided in the current project structure, but this is a standard section.)
