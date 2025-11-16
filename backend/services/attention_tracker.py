import torch
import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
import time

from models.config import (
    AttentionConfig,
    DecayMode,
    AggregationMode,
    TokenAttention,
    GenerationStep,
    DistanceWeightMode
)


class AttentionTracker:
    """
    Tracks and aggregates attention scores across generation steps.

    Handles:
    - Extraction of attention weights from model outputs
    - Aggregation across layers and heads
    - Temporal decay of attention scores
    - Normalization and visualization preparation
    """

    def __init__(self, config: AttentionConfig):
        self.config = config

        # Track cumulative attention for each token position
        # Format: {position: {"score": float, "last_update": float, "count": int}}
        # All tokens start at 1.0 (fail bright principle)
        self.attention_history: Dict[int, Dict] = defaultdict(lambda: {
            "score": 1.0,
            "last_update": time.time(),
            "count": 0
        })

        # Store generation steps for replay
        self.generation_steps: List[GenerationStep] = []

        # DEPRECATED: tokens are now managed by ConversationState
        # This is kept for backward compatibility but not used
        self.tokens: List[Tuple[str, int]] = []

        self.start_time = time.time()

    def reset(self):
        """Reset tracker for a new generation"""
        self.attention_history.clear()
        self.generation_steps = []
        self.tokens = []
        self.start_time = time.time()

    def sync_with_conversation_state(self, conversation_tokens: List[TokenAttention]):
        """
        Sync attention tracker with conversation state tokens.

        The ConversationState is the single source of truth for tokens.
        This method ensures the attention tracker knows about all tokens.

        Args:
            conversation_tokens: List of TokenAttention objects from ConversationState
        """
        # Initialize attention history for any tokens we don't have yet
        for token in conversation_tokens:
            if token.position not in self.attention_history:
                self.attention_history[token.position] = {
                    "score": token.attention_score,  # Start with the token's current score
                    "last_update": time.time(),
                    "count": 0
                }

    def add_tokens(self, token_texts: List[str], token_ids: List[int]):
        """DEPRECATED: Tokens are now managed by ConversationState"""
        # Keep for backward compatibility but do nothing
        pass

    def extract_attention(
        self,
        attentions: Tuple[torch.Tensor, ...],
        new_token_position: int
    ) -> np.ndarray:
        """
        Extract and aggregate attention weights for all tokens.

        Args:
            attentions: Tuple of attention tensors from model output
                       Each tensor shape: (batch, num_heads, seq_len, seq_len)
            new_token_position: Position of the newly generated token

        Returns:
            Array of aggregated attention scores for each token position
        """
        # Convert tuple of tensors to single tensor: (num_layers, batch, num_heads, seq_len, seq_len)
        attention_tensor = torch.stack([attn.squeeze(0) for attn in attentions])

        # Extract attention FROM the new token TO all previous tokens
        # Shape: (num_layers, num_heads, seq_len)
        if new_token_position < attention_tensor.shape[-1]:
            token_attention = attention_tensor[:, :, new_token_position, :]
        else:
            # Handle case where position is exactly at sequence length
            token_attention = attention_tensor[:, :, -1, :]

        # Aggregate based on configuration
        aggregated = self._aggregate_attention(token_attention)

        # Convert to float32 for numpy compatibility (bfloat16 not supported)
        return aggregated.float().cpu().numpy()

    def _calculate_distance_weight(self, raw_attention: float, distance: int) -> float:
        """
        Apply distance weighting to raw attention.

        The further a token is from the generation head, the more interesting
        the attention becomes. Local attention (current sentence/paragraph) is
        structural noise. Backward references (looking back 50+ tokens) are gold.

        Args:
            raw_attention: Raw attention value from model (0.0-1.0)
            distance: Distance in tokens from generation head

        Returns:
            Weighted attention value
        """
        mode = self.config.distance_weight_mode
        min_dist = self.config.min_distance
        scale = self.config.distance_scale

        # Filter out local attention (structural noise)
        if distance < min_dist:
            return 0.0  # Ignore attention within minimum distance

        if mode == DistanceWeightMode.NONE:
            return raw_attention

        elif mode == DistanceWeightMode.THRESHOLD:
            # Simple threshold - count attention beyond min_distance at full value
            return raw_attention

        elif mode == DistanceWeightMode.LINEAR:
            # Linear scaling: attention * (distance / scale)
            multiplier = distance / scale
            return raw_attention * multiplier

        elif mode == DistanceWeightMode.LOGARITHMIC:
            # Logarithmic scaling: attention * log(distance)
            # This is recommended - captures diminishing returns of distance
            multiplier = np.log(max(distance, 1)) / np.log(scale)
            return raw_attention * multiplier

        elif mode == DistanceWeightMode.SQUARE_ROOT:
            # Square root scaling: attention * sqrt(distance)
            multiplier = np.sqrt(distance) / np.sqrt(scale)
            return raw_attention * multiplier

        else:
            return raw_attention

    def _aggregate_attention(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Aggregate attention across layers and heads.

        Args:
            attention: Tensor of shape (num_layers, num_heads, seq_len)

        Returns:
            Tensor of shape (seq_len,) with aggregated scores
        """
        mode = self.config.aggregation_mode

        if mode == AggregationMode.MEAN:
            # Average across all layers and heads
            return attention.mean(dim=(0, 1))

        elif mode == AggregationMode.MAX:
            # Take maximum across layers and heads
            return attention.amax(dim=(0, 1))

        elif mode == AggregationMode.LAST_LAYER:
            # Only use last layer, average heads
            return attention[-1].mean(dim=0)

        elif mode == AggregationMode.WEIGHTED_LAYERS:
            # Weight later layers more heavily
            if self.config.layer_weights is None:
                # Default: linear increase in weight for later layers
                num_layers = attention.shape[0]
                weights = torch.linspace(0.5, 1.5, num_layers, device=attention.device)
            else:
                weights = torch.tensor(self.config.layer_weights, device=attention.device)

            # Normalize weights
            weights = weights / weights.sum()

            # Apply weights to layers, then average heads
            weighted = attention.mean(dim=1)  # Average heads first: (num_layers, seq_len)
            weighted = (weighted.T * weights).T  # Apply layer weights
            return weighted.sum(dim=0)  # Sum across layers

        else:
            return attention.mean(dim=(0, 1))

    def update_attention(
        self,
        attentions: Tuple[torch.Tensor, ...],
        token_obj: TokenAttention,
        step: int,
        conversation_tokens: List[TokenAttention]
    ) -> GenerationStep:
        """
        Update attention tracking with a new generation step.

        Uses ConversationState tokens as the single source of truth.

        Args:
            attentions: Raw attention tensors from model
            token_obj: The newly generated token object
            step: Generation step number
            conversation_tokens: Full list of tokens from ConversationState

        Returns:
            GenerationStep with current attention state
        """
        current_time = time.time()
        new_position = token_obj.position

        # Extract attention scores for all tokens
        attention_scores = self.extract_attention(attentions, new_position)

        # Debug: log attention statistics
        import logging
        logger = logging.getLogger(__name__)
        if step == 0:
            logger.info(f"[Step {step}] DECAY CONFIG - mode: {self.config.decay_mode}, rate: {self.config.decay_rate}")
            logger.info(f"[Step {step}] DISTANCE WEIGHTING - mode: {self.config.distance_weight_mode}, min_dist: {self.config.min_distance}, scale: {self.config.distance_scale}")
        logger.info(f"[Step {step}] Raw attention - min: {attention_scores.min():.6f}, max: {attention_scores.max():.6f}, mean: {attention_scores.mean():.6f}")

        # Filter to active (non-deleted) context tokens only
        # The attention tensor corresponds to these active tokens only
        active_context_tokens = [t for t in conversation_tokens if not t.deleted and t.position < new_position]

        # Update cumulative attention with decay for CONTEXT tokens only (not the new token)
        context_attentions = []
        for tensor_idx, conv_token in enumerate(active_context_tokens):
            # Pinned tokens (special tokens) always stay at brightness 1.0
            if conv_token.pinned:
                updated_score = 1.0
                old_data = self.attention_history[conv_token.position]
                old_data["score"] = 1.0
                old_data["last_update"] = current_time
                old_data["count"] += 1

                context_attentions.append(TokenAttention(
                    token=conv_token.token,
                    token_id=conv_token.token_id,
                    position=conv_token.position,
                    attention_score=1.0,
                    raw_attention={"step": step, "value": 0.0},
                    turn_id=conv_token.turn_id,
                    message_role=conv_token.message_role,
                    sentence_id=conv_token.sentence_id,
                    line_id=conv_token.line_id,
                    pinned=True,
                    deleted=False
                ))
                continue

            # Regular token processing with decay
            old_data = self.attention_history[conv_token.position]
            raw_attention = float(attention_scores[tensor_idx])  # Use tensor index
            old_data["count"] += 1

            # Calculate distance from generation head
            distance = new_position - conv_token.position

            # Apply distance weighting - filter out local attention, amplify backward references
            weighted_attention = self._calculate_distance_weight(raw_attention, distance)

            # Update score: previous + weighted_attention - decay
            # Clamp to [0, 1]
            updated_score = old_data["score"] + weighted_attention - self.config.decay_rate
            updated_score = max(0.0, min(1.0, updated_score))

            # Debug: log interesting cases
            if step < 10 and (conv_token.position == new_position - 1 or distance > 50):
                logger.info(f"[Step {step}] TOKEN[{conv_token.position}]: dist={distance}, raw={raw_attention:.6f}, weighted={weighted_attention:.6f}, old={old_data['score']:.4f}, new={updated_score:.4f}")

            old_data["score"] = updated_score
            old_data["last_update"] = current_time

            context_attentions.append(TokenAttention(
                token=conv_token.token,
                token_id=conv_token.token_id,
                position=conv_token.position,
                attention_score=updated_score,  # Full precision
                raw_attention={"step": step, "value": raw_attention},  # Full precision
                turn_id=conv_token.turn_id,
                message_role=conv_token.message_role,
                sentence_id=conv_token.sentence_id,
                line_id=conv_token.line_id,
                pinned=False,
                deleted=False
            ))

        # Skip normalization - scores are already in [0, 1] range
        # Normalization was causing new tokens to drop to ~0.07
        logger.info(f"[Step {step}] Normalize setting: {self.config.normalize}, Boost: {self.config.boost_multiplier}")

        # New token attention - ALWAYS 1.0 (fail bright principle)
        # New tokens start at maximum brightness until attention is computed
        new_token_attention = TokenAttention(
            token=token_obj.token,
            token_id=token_obj.token_id,
            position=new_position,
            attention_score=1.0,  # Always fail bright for new tokens
            turn_id=token_obj.turn_id,
            message_role=token_obj.message_role,
            sentence_id=token_obj.sentence_id,
            line_id=token_obj.line_id,
            pinned=token_obj.pinned,  # Preserve pinned status
            deleted=False  # New tokens are never deleted
        )

        # Create generation step
        gen_step = GenerationStep(
            step=step,
            new_token=new_token_attention,
            context_attentions=context_attentions
        )

        self.generation_steps.append(gen_step)
        return gen_step

    def _apply_decay(self, score: float, time_delta: float) -> float:
        """Apply decay to attention score based on time elapsed"""
        mode = self.config.decay_mode
        rate = self.config.decay_rate

        if mode == DecayMode.NONE:
            return score

        elif mode == DecayMode.EXPONENTIAL:
            # Exponential decay: score * e^(-rate * time)
            return score * np.exp(-rate * time_delta)

        elif mode == DecayMode.LINEAR:
            # Linear decay: score * max(0, 1 - rate * time)
            decay_factor = max(0.0, 1.0 - rate * time_delta)
            return score * decay_factor

        elif mode == DecayMode.RECENCY_WEIGHTED:
            # Decay based on number of steps, not time
            # This is handled in update_attention via moving average
            return score

        return score

    def _normalize_scores(self, attentions: List[TokenAttention]) -> List[TokenAttention]:
        """Normalize and scale attention scores for visualization"""
        if not attentions:
            return attentions

        # Apply boost multiplier FIRST to exaggerate differences
        scores = [ta.attention_score * self.config.boost_multiplier for ta in attentions]
        min_score = min(scores)
        max_score = max(scores)

        if max_score - min_score < 1e-6:
            # All scores are essentially the same
            return attentions

        # Normalize to [0, 1] based on min/max
        normalized_scores = [(s - min_score) / (max_score - min_score) for s in scores]

        # Apply scaling mode
        from models.config import ScalingMode
        mode = self.config.scaling_mode
        factor = self.config.scaling_factor

        if mode == ScalingMode.LINEAR:
            # Keep as-is
            scaled_scores = normalized_scores

        elif mode == ScalingMode.LOG:
            # Logarithmic scaling - expands small differences
            import numpy as np
            scaled_scores = [np.log1p(s * 10) / np.log1p(10) for s in normalized_scores]

        elif mode == ScalingMode.POWER:
            # Power scaling - factor < 1 expands low values, factor > 1 compresses
            scaled_scores = [s ** (1.0 / factor) for s in normalized_scores]

        elif mode == ScalingMode.PERCENTILE:
            # Top X% (defined by factor) get boosted
            import numpy as np
            threshold_percentile = 100 - (factor * 10)  # factor=2 means top 80%
            threshold = np.percentile(normalized_scores, threshold_percentile)
            scaled_scores = []
            for s in normalized_scores:
                if s >= threshold:
                    # Map threshold->1.0 to 0.5->1.0
                    scaled = 0.5 + 0.5 * (s - threshold) / (1.0 - threshold) if threshold < 1.0 else 1.0
                else:
                    # Map 0->threshold to 0->0.5
                    scaled = 0.5 * s / threshold if threshold > 0 else 0.0
                scaled_scores.append(scaled)
        else:
            scaled_scores = normalized_scores

        # Create new TokenAttention objects with scaled scores
        normalized = []
        for ta, scaled_score in zip(attentions, scaled_scores):
            # Pinned tokens always stay at 1.0, skip normalization
            if ta.pinned:
                normalized.append(ta)
                continue

            # Clamp to [0, 1]
            scaled_score = max(0.0, min(1.0, scaled_score))
            normalized.append(TokenAttention(
                token=ta.token,
                token_id=ta.token_id,
                position=ta.position,
                attention_score=scaled_score,
                raw_attention=ta.raw_attention,
                turn_id=ta.turn_id,
                message_role=ta.message_role,
                sentence_id=ta.sentence_id,
                line_id=ta.line_id,
                pinned=False
            ))

        return normalized

    def get_current_state(self) -> List[TokenAttention]:
        """Get current attention state for all tokens"""
        current_time = time.time()
        token_attentions = []

        for pos, (token_text, token_id) in enumerate(self.tokens):
            data = self.attention_history[pos]
            time_since_update = current_time - data["last_update"]
            score = self._apply_decay(data["score"], time_since_update)

            token_attentions.append(TokenAttention(
                token=token_text,
                token_id=token_id,
                position=pos,
                attention_score=score
            ))

        if self.config.normalize:
            token_attentions = self._normalize_scores(token_attentions)

        return token_attentions
