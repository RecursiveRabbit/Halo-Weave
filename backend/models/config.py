from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum


class DecayMode(str, Enum):
    """Decay algorithm for attention scores over time"""
    NONE = "none"  # No decay, just show current attention
    ADDITIVE = "additive"  # Accumulate attention, subtract fixed decay each step
    EXPONENTIAL = "exponential"  # Exponential decay: score * exp(-lambda * time)
    LINEAR = "linear"  # Linear decay: score * max(0, 1 - decay_rate * time)
    RECENCY_WEIGHTED = "recency_weighted"  # More weight to recent tokens


class AggregationMode(str, Enum):
    """How to aggregate attention across layers and heads"""
    MEAN = "mean"  # Average across all layers and heads
    MAX = "max"  # Take maximum attention value
    LAST_LAYER = "last_layer"  # Only use last layer
    WEIGHTED_LAYERS = "weighted_layers"  # Weight later layers more heavily


class ScalingMode(str, Enum):
    """Scaling mode for attention visualization"""
    LINEAR = "linear"  # Linear mapping (current behavior)
    LOG = "log"  # Logarithmic - expands small differences
    POWER = "power"  # Power scaling - compress or expand range
    PERCENTILE = "percentile"  # Top X% get high colors


class DistanceWeightMode(str, Enum):
    """How to weight attention by distance from generation head"""
    NONE = "none"  # No distance weighting (current behavior)
    THRESHOLD = "threshold"  # Ignore attention within min_distance, count beyond
    LINEAR = "linear"  # Linear scaling: attention * (distance / normalizer)
    LOGARITHMIC = "logarithmic"  # Log scaling: attention * log(distance)
    SQUARE_ROOT = "square_root"  # Sqrt scaling: attention * sqrt(distance)


class GenerationConfig(BaseModel):
    """Configuration for text generation"""
    model_name: str = Field(default="Qwen/Qwen2.5-7B-Instruct", description="HuggingFace model identifier")
    max_length: int = Field(default=150, ge=1, le=2048, description="Maximum generation length")
    temperature: float = Field(default=1.0, ge=0.1, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling threshold")
    top_k: int = Field(default=50, ge=0, description="Top-k sampling")
    do_sample: bool = Field(default=True, description="Whether to sample or use greedy")
    offload_kv_cache: bool = Field(default=False, description="Offload KV cache to CPU to save VRAM (experimental)")


class AttentionConfig(BaseModel):
    """Configuration for attention tracking and visualization"""
    decay_mode: DecayMode = Field(default=DecayMode.ADDITIVE)
    decay_rate: float = Field(default=0.003, ge=0.0, le=1.0, description="Amount to subtract per generation step")
    aggregation_mode: AggregationMode = Field(default=AggregationMode.MEAN)
    layer_weights: Optional[List[float]] = Field(default=None, description="Weights for weighted_layers mode")
    normalize: bool = Field(default=True, description="Normalize attention scores to [0, 1]")
    scaling_mode: ScalingMode = Field(default=ScalingMode.POWER, description="How to scale attention for visualization")
    scaling_factor: float = Field(default=2.0, ge=0.1, le=10.0, description="Scaling sensitivity (for power/percentile modes)")
    boost_multiplier: float = Field(default=10.0, ge=1.0, le=100.0, description="Direct multiplier for attention scores before normalization")

    # Distance weighting - filter out local/structural attention, highlight backward references
    distance_weight_mode: DistanceWeightMode = Field(default=DistanceWeightMode.LOGARITHMIC, description="How to weight attention by distance")
    min_distance: int = Field(default=20, ge=0, le=200, description="Minimum distance (tokens back) to count attention")
    distance_scale: float = Field(default=10.0, ge=1.0, le=100.0, description="Scaling factor for distance weighting")


class ChatMessage(BaseModel):
    """A chat message"""
    role: str = Field(description="Role: 'user', 'Qwen', or 'system'")
    content: str = Field(description="Message content")


class GenerationRequest(BaseModel):
    """Request for text generation"""
    messages: List[ChatMessage] = Field(description="Conversation history")
    generation_config: Optional[GenerationConfig] = None
    attention_config: Optional[AttentionConfig] = None
    stream: bool = Field(default=True, description="Whether to stream response")
    system_prompt: Optional[str] = Field(
        default="You are Qwen, an AI participating in a research project.",
        description="System prompt that sets the AI's behavior and personality"
    )
    max_context_tokens: Optional[int] = Field(
        default=None,
        description="Maximum context tokens before pruning (None = no limit)"
    )


class TokenAttention(BaseModel):
    """Attention data for a single token"""
    token: str = Field(description="The token text")
    token_id: int = Field(description="Token ID")
    position: int = Field(description="Position in sequence")
    attention_score: float = Field(description="Aggregated attention score")
    raw_attention: Optional[Dict[str, Any]] = Field(default=None, description="Raw attention weights")

    # Grouping metadata for visualization and pruning
    turn_id: int = Field(default=0, description="Which conversation turn (0, 1, 2...)")
    message_role: str = Field(default="user", description="Message role: system/user/Qwen")
    sentence_id: int = Field(default=0, description="Sentence number within this message")
    line_id: int = Field(default=0, description="Line number within this message")

    # Special token handling
    pinned: bool = Field(default=False, description="If True, this token's brightness is pinned at 1.0 (never decays, never pruned)")
    deleted: bool = Field(default=False, description="Soft-delete flag - token is excluded from context but preserved in history")


class GenerationStep(BaseModel):
    """Data for a single generation step"""
    step: int = Field(description="Generation step number")
    new_token: TokenAttention = Field(description="Newly generated token")
    context_attentions: List[TokenAttention] = Field(description="Updated attention for all context tokens")


class GenerationResponse(BaseModel):
    """Complete generation response"""
    message: ChatMessage = Field(description="Generated message")
    tokens: List[TokenAttention] = Field(description="All tokens with final attention scores")
    generation_steps: Optional[List[GenerationStep]] = Field(default=None, description="Step-by-step data for replay")
