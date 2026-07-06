"""
Advanced Text Preprocessor for Yelp Dataset
Handles review summarization and semantic feature extraction for POI recommendation
"""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from typing import List, Dict, Tuple
import numpy as np
from collections import Counter

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class YelpTextPreprocessor:
    """Advanced text preprocessing for Yelp reviews with summarization"""
    
    def __init__(self, max_tokens: int = 512, summary_sentences: int = 3):
        """
        Initialize the text preprocessor
        
        Args:
            max_tokens: Maximum tokens for LLM input
            summary_sentences: Number of sentences to keep in summary
        """
        self.max_tokens = max_tokens
        self.summary_sentences = summary_sentences
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.\!\?\,\-\']', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_key_sentences(self, text: str, num_sentences: int = None) -> List[str]:
        """
        Extract key sentences from text using TF-IDF like scoring
        
        Args:
            text: Input text
            num_sentences: Number of sentences to extract
            
        Returns:
            List of key sentences
        """
        if num_sentences is None:
            num_sentences = self.summary_sentences
        
        # Tokenize into sentences
        sentences = sent_tokenize(text)
        
        if len(sentences) <= num_sentences:
            return sentences
        
        # Calculate sentence scores based on word frequency
        words = word_tokenize(text.lower())
        words = [w for w in words if w.isalnum() and w not in self.stop_words]
        word_freq = Counter(words)
        
        sentence_scores = {}
        for i, sentence in enumerate(sentences):
            words_in_sentence = [w.lower() for w in word_tokenize(sentence) if w.isalnum()]
            score = sum(word_freq[w] for w in words_in_sentence if w in word_freq)
            sentence_scores[i] = score
        
        # Select top sentences (maintaining order)
        top_indices = sorted(
            sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:num_sentences],
            key=lambda x: x[0]
        )
        top_indices = [idx for idx, _ in top_indices]
        
        return [sentences[i] for i in top_indices]
    
    def summarize_review(self, review_text: str) -> str:
        """
        Summarize a long review to key sentences
        
        Args:
            review_text: Full review text
            
        Returns:
            Summarized review
        """
        # Clean text
        cleaned = self.clean_text(review_text)
        
        if not cleaned:
            return ""
        
        # Extract key sentences
        key_sentences = self.extract_key_sentences(cleaned, self.summary_sentences)
        
        # Join sentences
        summary = ' '.join(key_sentences)
        
        return summary
    
    def truncate_to_tokens(self, text: str, max_tokens: int = None) -> str:
        """
        Truncate text to maximum token length
        
        Args:
            text: Input text
            max_tokens: Maximum tokens allowed
            
        Returns:
            Truncated text
        """
        if max_tokens is None:
            max_tokens = self.max_tokens
        
        # Simple approximation: 1 token ≈ 1.3 words
        max_words = int(max_tokens / 1.3)
        
        words = text.split()
        if len(words) <= max_words:
            return text
        
        return ' '.join(words[:max_words])
    
    def extract_sentiment_indicators(self, text: str) -> Dict[str, float]:
        """
        Extract sentiment indicators from text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment scores
        """
        positive_words = {
            'excellent', 'great', 'amazing', 'wonderful', 'fantastic', 'perfect',
            'love', 'best', 'awesome', 'outstanding', 'superb', 'delicious',
            'friendly', 'helpful', 'clean', 'fresh', 'professional', 'quality'
        }
        
        negative_words = {
            'terrible', 'awful', 'bad', 'horrible', 'worst', 'poor', 'hate',
            'disappointing', 'disgusting', 'dirty', 'rude', 'slow', 'expensive',
            'overpriced', 'mediocre', 'stale', 'cold', 'unprofessional'
        }
        
        text_lower = text.lower()
        words = set(word_tokenize(text_lower))
        
        positive_count = len(words & positive_words)
        negative_count = len(words & negative_words)
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            return {'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
        
        return {
            'positive': positive_count / total_sentiment_words,
            'negative': negative_count / total_sentiment_words,
            'neutral': 1.0 - (positive_count + negative_count) / total_sentiment_words
        }
    
    def extract_aspect_mentions(self, text: str) -> Dict[str, int]:
        """
        Extract mentions of different aspects (food, service, ambiance, etc.)
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with aspect mention counts
        """
        aspects = {
            'food': ['food', 'dish', 'meal', 'cuisine', 'taste', 'flavor', 'flavour'],
            'service': ['service', 'staff', 'waiter', 'waitress', 'server', 'attendant'],
            'ambiance': ['ambiance', 'atmosphere', 'decor', 'decoration', 'environment'],
            'price': ['price', 'cost', 'expensive', 'cheap', 'affordable', 'value'],
            'cleanliness': ['clean', 'dirty', 'hygiene', 'sanitary', 'messy']
        }
        
        text_lower = text.lower()
        aspect_counts = {}
        
        for aspect, keywords in aspects.items():
            count = sum(text_lower.count(keyword) for keyword in keywords)
            aspect_counts[aspect] = count
        
        return aspect_counts
    
    def prepare_for_llm(self, review_text: str, business_name: str = "", 
                       business_category: str = "") -> str:
        """
        Prepare review text for LLM processing
        
        Args:
            review_text: Review text
            business_name: Name of the business
            business_category: Category of the business
            
        Returns:
            Formatted text for LLM
        """
        # Clean and summarize
        cleaned = self.clean_text(review_text)
        summarized = self.summarize_review(cleaned)
        truncated = self.truncate_to_tokens(summarized)
        
        # Build context
        context = ""
        if business_name:
            context += f"Business: {business_name}. "
        if business_category:
            context += f"Category: {business_category}. "
        
        context += f"Review: {truncated}"
        
        return context
    
    def batch_process_reviews(self, reviews: List[str], business_names: List[str] = None,
                             business_categories: List[str] = None) -> List[str]:
        """
        Process multiple reviews in batch
        
        Args:
            reviews: List of review texts
            business_names: List of business names
            business_categories: List of business categories
            
        Returns:
            List of processed texts for LLM
        """
        processed = []
        
        for i, review in enumerate(reviews):
            name = business_names[i] if business_names else ""
            category = business_categories[i] if business_categories else ""
            
            processed_text = self.prepare_for_llm(review, name, category)
            processed.append(processed_text)
        
        return processed


class YelpDataAugmenter:
    """Augment Yelp data with semantic features"""
    
    def __init__(self):
        self.preprocessor = YelpTextPreprocessor()
    
    def create_semantic_features(self, business_info: Dict, reviews: List[str]) -> Dict:
        """
        Create semantic features from business info and reviews
        
        Args:
            business_info: Dictionary with business metadata
            reviews: List of review texts
            
        Returns:
            Dictionary with semantic features
        """
        # Summarize reviews
        summarized_reviews = [self.preprocessor.summarize_review(r) for r in reviews]
        combined_text = ' '.join(summarized_reviews)
        
        # Extract sentiment
        sentiment = self.preprocessor.extract_sentiment_indicators(combined_text)
        
        # Extract aspects
        aspects = self.preprocessor.extract_aspect_mentions(combined_text)
        
        # Prepare for LLM
        business_name = business_info.get('name', '')
        business_category = business_info.get('categories', '')
        llm_input = self.preprocessor.prepare_for_llm(
            combined_text, business_name, business_category
        )
        
        return {
            'llm_input': llm_input,
            'sentiment': sentiment,
            'aspects': aspects,
            'summarized_reviews': summarized_reviews,
            'review_count': len(reviews),
            'avg_review_length': np.mean([len(r.split()) for r in reviews])
        }


def preprocess_yelp_reviews(business_df, review_df, output_file: str = None) -> Dict:
    """
    Main function to preprocess all Yelp reviews
    
    Args:
        business_df: Business DataFrame
        review_df: Review DataFrame
        output_file: Optional file to save processed data
        
    Returns:
        Dictionary with processed semantic features
    """
    preprocessor = YelpTextPreprocessor()
    augmenter = YelpDataAugmenter()
    
    semantic_features = {}
    
    # Group reviews by business
    reviews_by_business = review_df.groupby('business_id')['text'].apply(list).to_dict()
    
    for _, business in business_df.iterrows():
        bid = business['business_id']
        
        if bid in reviews_by_business:
            reviews = reviews_by_business[bid]
            
            # Create semantic features
            features = augmenter.create_semantic_features(
                {
                    'name': business.get('name', ''),
                    'categories': business.get('categories', '')
                },
                reviews
            )
            
            semantic_features[bid] = features
    
    if output_file:
        import pickle
        with open(output_file, 'wb') as f:
            pickle.dump(semantic_features, f)
        print(f"Saved semantic features to {output_file}")
    
    return semantic_features


if __name__ == "__main__":
    print("Yelp Text Preprocessor Module")
    print("Handles review summarization and semantic feature extraction")
