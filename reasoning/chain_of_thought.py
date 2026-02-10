"""
Chain-of-Thought (CoT) Reasoning Module
========================================
Generates interpretable reasoning chains for sentiment predictions.

Innovation: Combines model attention patterns with financial domain knowledge
to produce human-readable explanations for why a particular sentiment was predicted.

Approach:
  1. Extract token-level attention weights from the model
  2. Identify the most influential tokens/phrases
  3. Map influential tokens to financial sentiment lexicon
  4. Generate structured reasoning chains explaining the decision

This provides transparency and interpretability — critical for financial applications
where stakeholders need to understand WHY a model made its prediction.
"""

import numpy as np
import torch
from transformers import AutoTokenizer
from collections import OrderedDict

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ========================== Financial Sentiment Lexicon ==========================
# Domain-specific keyword lexicon for reasoning
POSITIVE_KEYWORDS = {
    "increase", "increased", "rise", "rose", "grew", "growth", "gain", "gains",
    "profit", "profits", "profitable", "improve", "improved", "improvement",
    "higher", "surge", "surged", "strong", "strength", "upgrade", "upgraded",
    "outperform", "exceeded", "exceed", "beat", "beats", "record", "positive",
    "dividend", "expand", "expansion", "recovery", "recovered", "optimistic",
    "boost", "boosted", "success", "successful", "up", "upward", "benefit",
    "revenue", "earnings", "doubled", "tripled",
}

NEGATIVE_KEYWORDS = {
    "decrease", "decreased", "decline", "declined", "fall", "fell", "loss",
    "losses", "drop", "dropped", "lower", "cut", "cuts", "reduce", "reduced",
    "down", "downward", "negative", "weak", "weakness", "downgrade",
    "underperform", "miss", "missed", "disappointing", "layoff", "layoffs",
    "restructuring", "closure", "shut", "shutdown", "debt", "deficit",
    "deteriorate", "deteriorated", "risk", "worse", "worst", "penalty",
    "bankruptcy", "recession", "slump", "plunge", "plunged", "crisis",
}

NEUTRAL_KEYWORDS = {
    "announced", "said", "reported", "plan", "plans", "planning", "expected",
    "according", "agreement", "signed", "appointed", "named", "launched",
    "completed", "acquired", "acquisition", "merger", "partnership",
    "entered", "proposed", "approved", "renewed", "filed", "submitted",
}


class ChainOfThoughtReasoner:
    """
    Generates Chain-of-Thought reasoning for sentiment predictions.
    
    For each prediction, produces a structured explanation:
      Step 1: Identify key tokens based on attention weights
      Step 2: Classify key tokens using financial sentiment lexicon
      Step 3: Analyze numerical indicators (percentages, amounts)
      Step 4: Synthesize reasoning and provide judgment basis
    """
    
    def __init__(self, tokenizer=None, top_k=None):
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.BACKBONE_MODEL)
        self.top_k = top_k or config.COT_TOP_K_TOKENS
    
    def _get_key_tokens(self, input_ids, attention_weights, attention_mask):
        """
        Extract the most important tokens based on attention weights.
        
        Args:
            input_ids: (L,) token IDs
            attention_weights: (L,) attention scores from multi-scale attention
            attention_mask: (L,) mask
        
        Returns:
            list of (token_str, attention_score) tuples
        """
        # Decode tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.tolist())
        
        # Apply mask and get top-K
        masked_weights = attention_weights * attention_mask.float().numpy()
        
        # Get top-K indices
        top_indices = np.argsort(masked_weights)[::-1][:self.top_k]
        
        key_tokens = []
        for idx in top_indices:
            token = tokens[idx]
            if token in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            # Clean subword tokens
            token_clean = token.replace("##", "")
            if len(token_clean) > 1:  # skip single chars
                key_tokens.append((token_clean, float(masked_weights[idx])))
        
        return key_tokens
    
    def _classify_key_tokens(self, key_tokens):
        """
        Classify key tokens using the financial sentiment lexicon.
        
        Returns:
            dict with positive_tokens, negative_tokens, neutral_tokens
        """
        positive_found = []
        negative_found = []
        neutral_found = []
        
        for token, score in key_tokens:
            token_lower = token.lower()
            if token_lower in POSITIVE_KEYWORDS:
                positive_found.append((token, score))
            elif token_lower in NEGATIVE_KEYWORDS:
                negative_found.append((token, score))
            elif token_lower in NEUTRAL_KEYWORDS:
                neutral_found.append((token, score))
        
        return {
            "positive": positive_found,
            "negative": negative_found,
            "neutral": neutral_found,
        }
    
    def _analyze_numerical_context(self, text):
        """
        Analyze numerical indicators in the text.
        Percentages, financial amounts, and comparisons provide strong signals.
        """
        import re
        
        findings = []
        
        # Check for percentage changes
        pct_matches = re.findall(r'([\d,.]+)\s*%', text)
        if pct_matches:
            findings.append(f"Contains numerical percentage(s): {', '.join(pct_matches)}%")
        
        # Check for currency amounts
        currency_matches = re.findall(r'(EUR|USD|GBP)\s*[\d,.]+\s*(mn|m|bn|b|million|billion)?', text, re.IGNORECASE)
        if currency_matches:
            findings.append(f"Contains financial amount(s): {len(currency_matches)} currency reference(s)")
        
        # Check for comparison words
        if re.search(r'\b(from|compared to|up from|down from|versus|vs)\b', text, re.IGNORECASE):
            findings.append("Contains comparison/change language")
        
        return findings
    
    def generate_reasoning(self, text, input_ids, attention_weights, 
                           attention_mask, prediction, confidence, 
                           gate_probs=None):
        """
        Generate a complete Chain-of-Thought reasoning for one prediction.
        
        Args:
            text: original text string
            input_ids: (L,) tensor of token IDs
            attention_weights: (L,) numpy array of attention scores
            attention_mask: (L,) tensor of attention mask
            prediction: predicted sentiment (int)
            confidence: prediction confidence (float)
            gate_probs: (E,) expert gating probabilities
        
        Returns:
            dict with structured reasoning
        """
        predicted_label = config.ID2LABEL[prediction]
        
        # Step 1: Identify key tokens
        key_tokens = self._get_key_tokens(input_ids, attention_weights, attention_mask)
        
        # Step 2: Lexicon-based classification
        token_classes = self._classify_key_tokens(key_tokens)
        
        # Step 3: Numerical analysis
        numerical_findings = self._analyze_numerical_context(text)
        
        # Step 4: Expert analysis
        expert_info = ""
        if gate_probs is not None:
            top_expert = np.argmax(gate_probs)
            expert_info = f"Primary expert: Expert-{top_expert} (weight={gate_probs[top_expert]:.3f})"
        
        # Step 5: Synthesize reasoning
        reasoning_steps = []
        
        # Step 1 text
        key_token_strs = [f"'{t}' ({s:.3f})" for t, s in key_tokens[:5]]
        reasoning_steps.append(
            f"Step 1 - Key Tokens Identified: The model focused primarily on: "
            f"{', '.join(key_token_strs)}"
        )
        
        # Step 2 text
        pos_count = len(token_classes["positive"])
        neg_count = len(token_classes["negative"])
        neu_count = len(token_classes["neutral"])
        
        sentiment_signals = []
        if pos_count > 0:
            pos_tokens = [t for t, _ in token_classes["positive"]]
            sentiment_signals.append(f"{pos_count} positive signal(s): [{', '.join(pos_tokens)}]")
        if neg_count > 0:
            neg_tokens = [t for t, _ in token_classes["negative"]]
            sentiment_signals.append(f"{neg_count} negative signal(s): [{', '.join(neg_tokens)}]")
        if neu_count > 0:
            neu_tokens = [t for t, _ in token_classes["neutral"]]
            sentiment_signals.append(f"{neu_count} neutral signal(s): [{', '.join(neu_tokens)}]")
        
        reasoning_steps.append(
            f"Step 2 - Sentiment Lexicon Analysis: Found " + 
            "; ".join(sentiment_signals) if sentiment_signals else 
            "Step 2 - Sentiment Lexicon Analysis: No domain keywords matched"
        )
        
        # Step 3 text
        if numerical_findings:
            reasoning_steps.append(
                f"Step 3 - Financial Indicators: " + "; ".join(numerical_findings)
            )
        else:
            reasoning_steps.append(
                "Step 3 - Financial Indicators: No significant numerical patterns detected"
            )
        
        # Step 4 text
        if expert_info:
            reasoning_steps.append(f"Step 4 - Expert Routing: {expert_info}")
        
        # Final judgment
        confidence_level = "high" if confidence > 0.8 else "medium" if confidence > 0.6 else "low"
        judgment = (
            f"Conclusion: Based on the analysis, the model predicts '{predicted_label}' "
            f"sentiment with {confidence_level} confidence ({confidence:.1%}). "
        )
        
        # Add explanation of why
        if predicted_label == "positive" and pos_count > neg_count:
            judgment += f"The prediction is primarily driven by positive financial indicators ({pos_count} positive vs {neg_count} negative signals)."
        elif predicted_label == "negative" and neg_count > pos_count:
            judgment += f"The prediction is primarily driven by negative financial signals ({neg_count} negative vs {pos_count} positive signals)."
        elif predicted_label == "neutral":
            judgment += "The text appears to be factual/informational without strong sentiment bias."
        else:
            judgment += "The prediction is based on contextual patterns learned by the model beyond simple keyword matching."
        
        reasoning_steps.append(judgment)
        
        return {
            "text": text,
            "prediction": predicted_label,
            "confidence": confidence,
            "key_tokens": key_tokens,
            "token_classes": token_classes,
            "numerical_findings": numerical_findings,
            "reasoning_steps": reasoning_steps,
            "expert_info": expert_info,
        }
    
    def batch_reasoning(self, texts, input_ids_batch, attention_weights_batch,
                        attention_masks_batch, predictions, confidences,
                        gate_probs_batch=None, max_samples=20):
        """
        Generate reasoning for a batch of predictions.
        
        Returns:
            list of reasoning dicts
        """
        results = []
        n = min(max_samples, len(texts))
        
        for i in range(n):
            gate_probs = gate_probs_batch[i] if gate_probs_batch is not None else None
            
            reasoning = self.generate_reasoning(
                text=texts[i],
                input_ids=input_ids_batch[i],
                attention_weights=attention_weights_batch[i],
                attention_mask=attention_masks_batch[i],
                prediction=predictions[i],
                confidence=confidences[i],
                gate_probs=gate_probs,
            )
            results.append(reasoning)
        
        return results
    
    def format_reasoning(self, reasoning_dict):
        """Format a single reasoning dict as a readable string."""
        lines = [
            f"{'='*70}",
            f"Text: {reasoning_dict['text'][:100]}...",
            f"Prediction: {reasoning_dict['prediction']} "
            f"(Confidence: {reasoning_dict['confidence']:.1%})",
            f"{'─'*70}",
        ]
        
        for step in reasoning_dict["reasoning_steps"]:
            lines.append(f"  {step}")
        
        lines.append(f"{'='*70}\n")
        
        return "\n".join(lines)
    
    def print_reasoning_batch(self, reasoning_list):
        """Print formatted reasoning for a batch."""
        print(f"\n{'#'*70}")
        print("CHAIN-OF-THOUGHT REASONING ANALYSIS")
        print(f"{'#'*70}\n")
        
        for r in reasoning_list:
            print(self.format_reasoning(r))
