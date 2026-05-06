import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import List, Dict

import ssl

# Disable SSL verification for NLTK downloads on macOS
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download punkt tokenizer if not already downloaded
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

def compute_bleu(reference: str, generated: str) -> float:
    """
    Computes sentence BLEU score for a generated code snippet against a reference.
    """
    ref_tokens = nltk.word_tokenize(reference)
    gen_tokens = nltk.word_tokenize(generated)
    
    # Use smoothing to prevent 0 scores for short snippets
    smoothie = SmoothingFunction().method4
    
    score = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
    return score



def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """
    Computes classification metrics for the given predictions.
    In our setup, True Label is always 1 (because the task has a valid solution).
    y_pred is 1 if it matches, 0 if it doesn't.
    """
    acc = accuracy_score(y_true, y_pred)
    
    # Using zero_division=0 to handle cases where there are no true positives predicted
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
