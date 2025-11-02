"""
Attention-based pruning analysis for context window optimization.

Aggregates token attention scores at sentence/turn level to identify
low-value context that can be safely removed.
"""

from typing import List, Dict, Tuple
from collections import defaultdict

from models.config import TokenAttention


class PruningAnalyzer:
    """
    Analyzes token attention patterns to recommend pruning targets.

    Key principle: Use MAX attention per group (sentence/turn).
    A sentence with even one bright token is valuable - only prune
    sentences where ALL tokens are uniformly dim.
    """

    def __init__(self):
        pass

    def aggregate_by_sentence(
        self,
        tokens: List[TokenAttention]
    ) -> Dict[Tuple[int, int, int], Dict]:
        """
        Aggregate attention scores by sentence.

        Returns dict keyed by (turn_id, sentence_id, message_role) with:
        {
            "max_attention": float,  # Peak brightness (what matters for pruning)
            "mean_attention": float,  # Average (for reference)
            "min_attention": float,  # Dimmest token
            "token_count": int,
            "tokens": List[TokenAttention],  # All tokens in this sentence
            "text": str  # Reconstructed text
        }
        """
        sentences = defaultdict(lambda: {
            "max_attention": 0.0,
            "mean_attention": 0.0,
            "min_attention": 1.0,
            "token_count": 0,
            "tokens": [],
            "text": ""
        })

        for token in tokens:
            key = (token.turn_id, token.sentence_id, token.message_role)
            sent_data = sentences[key]

            # Update max/min/mean
            sent_data["max_attention"] = max(sent_data["max_attention"], token.attention_score)
            sent_data["min_attention"] = min(sent_data["min_attention"], token.attention_score)
            sent_data["tokens"].append(token)
            sent_data["token_count"] += 1
            sent_data["text"] += token.token

        # Calculate means
        for key, data in sentences.items():
            if data["token_count"] > 0:
                total_attention = sum(t.attention_score for t in data["tokens"])
                data["mean_attention"] = total_attention / data["token_count"]

        return dict(sentences)

    def aggregate_by_turn(
        self,
        tokens: List[TokenAttention]
    ) -> Dict[Tuple[int, str], Dict]:
        """
        Aggregate attention scores by conversation turn.

        Returns dict keyed by (turn_id, message_role) with aggregated stats.
        """
        turns = defaultdict(lambda: {
            "max_attention": 0.0,
            "mean_attention": 0.0,
            "min_attention": 1.0,
            "token_count": 0,
            "sentence_count": 0,
            "tokens": []
        })

        for token in tokens:
            key = (token.turn_id, token.message_role)
            turn_data = turns[key]

            turn_data["max_attention"] = max(turn_data["max_attention"], token.attention_score)
            turn_data["min_attention"] = min(turn_data["min_attention"], token.attention_score)
            turn_data["tokens"].append(token)
            turn_data["token_count"] += 1

        # Calculate means
        for key, data in turns.items():
            if data["token_count"] > 0:
                total_attention = sum(t.attention_score for t in data["tokens"])
                data["mean_attention"] = total_attention / data["token_count"]

                # Count unique sentences in this turn
                unique_sentences = set(t.sentence_id for t in data["tokens"])
                data["sentence_count"] = len(unique_sentences)

        return dict(turns)

    def get_prunable_sentences(
        self,
        tokens: List[TokenAttention],
        max_attention_threshold: float = 0.3,
        preserve_recent_turns: int = 2
    ) -> List[Tuple[int, int, str, float]]:
        """
        Identify sentences that can be safely pruned.

        A sentence is prunable if:
        - Its MAX attention is below threshold (all tokens uniformly dim)
        - It's not in a recent turn (preserve_recent_turns)

        Args:
            tokens: List of all tokens
            max_attention_threshold: Only prune if peak brightness < this
            preserve_recent_turns: Never prune last N turns

        Returns:
            List of (turn_id, sentence_id, message_role, max_attention) tuples
        """
        sentences = self.aggregate_by_sentence(tokens)

        # Find the highest turn_id (most recent)
        if not tokens:
            return []

        max_turn_id = max(t.turn_id for t in tokens)
        cutoff_turn = max_turn_id - preserve_recent_turns

        prunable = []
        for (turn_id, sentence_id, role), data in sentences.items():
            # Check if prunable
            is_old_enough = turn_id <= cutoff_turn
            is_dim_enough = data["max_attention"] < max_attention_threshold

            if is_old_enough and is_dim_enough:
                prunable.append((turn_id, sentence_id, role, data["max_attention"]))

        # Sort by attention (lowest first = most prunable)
        prunable.sort(key=lambda x: x[3])

        return prunable

    def get_prunable_turns(
        self,
        tokens: List[TokenAttention],
        max_attention_threshold: float = 0.3,
        preserve_recent_turns: int = 2
    ) -> List[Tuple[int, str, float]]:
        """
        Identify entire conversation turns that can be pruned.

        A turn is prunable if:
        - Its MAX attention across all tokens is below threshold
        - It's not a recent turn

        Returns:
            List of (turn_id, message_role, max_attention) tuples
        """
        turns = self.aggregate_by_turn(tokens)

        if not tokens:
            return []

        max_turn_id = max(t.turn_id for t in tokens)
        cutoff_turn = max_turn_id - preserve_recent_turns

        prunable = []
        for (turn_id, role), data in turns.items():
            is_old_enough = turn_id <= cutoff_turn
            is_dim_enough = data["max_attention"] < max_attention_threshold

            if is_old_enough and is_dim_enough:
                prunable.append((turn_id, role, data["max_attention"]))

        prunable.sort(key=lambda x: x[2])

        return prunable

    def generate_pruning_report(
        self,
        tokens: List[TokenAttention],
        max_attention_threshold: float = 0.3
    ) -> Dict:
        """
        Generate a comprehensive pruning analysis report.

        Returns:
            Dict with statistics and recommendations
        """
        sentences = self.aggregate_by_sentence(tokens)
        turns = self.aggregate_by_turn(tokens)

        prunable_sents = self.get_prunable_sentences(tokens, max_attention_threshold)
        prunable_turns = self.get_prunable_turns(tokens, max_attention_threshold)

        # Calculate potential savings
        prunable_sent_tokens = sum(
            sentences[(turn_id, sent_id, role)]["token_count"]
            for turn_id, sent_id, role, _ in prunable_sents
        )

        prunable_turn_tokens = sum(
            turns[(turn_id, role)]["token_count"]
            for turn_id, role, _ in prunable_turns
        )

        total_tokens = len(tokens)

        return {
            "total_tokens": total_tokens,
            "total_sentences": len(sentences),
            "total_turns": len(turns),
            "prunable_sentences": len(prunable_sents),
            "prunable_turns": len(prunable_turns),
            "prunable_sentence_tokens": prunable_sent_tokens,
            "prunable_turn_tokens": prunable_turn_tokens,
            "sentence_savings_pct": (prunable_sent_tokens / total_tokens * 100) if total_tokens > 0 else 0,
            "turn_savings_pct": (prunable_turn_tokens / total_tokens * 100) if total_tokens > 0 else 0,
            "threshold": max_attention_threshold,
            "prunable_sentence_details": prunable_sents,
            "prunable_turn_details": prunable_turns
        }
