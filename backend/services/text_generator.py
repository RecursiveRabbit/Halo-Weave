import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Generator, Tuple, Optional
import logging

from models.config import (
    GenerationConfig,
    AttentionConfig,
    ChatMessage,
    GenerationStep,
    TokenAttention
)
from services.attention_tracker import AttentionTracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConversationState:
    """
    Maintains the conversation context as a token dictionary.

    This is the single source of truth for the conversation. We tokenize messages
    ONCE and store them as token objects. We never retokenize.

    Principles:
    - Tokenize once, never retokenize
    - New tokens start at brightness 1.0 (fail bright)
    - Can rebuild input_ids anytime from token list
    - Deterministic and fully controlled
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens: List[TokenAttention] = []
        self.processed_messages: List[ChatMessage] = []
        self.system_prompt: Optional[str] = None

        # Track grouping metadata
        self.current_turn_id: int = 0
        self.current_message_role: str = "user"
        self.current_sentence_id: int = 0
        self.current_line_id: int = 0

        # Special tokens that should be pinned (never decay, never pruned)
        # These preserve conversation structure - ONLY pin the markers, not role names
        self.special_token_strings = {
            '<|im_start|>', '<|im_end|>'
        }

    def add_new_messages(
        self,
        all_messages: List[ChatMessage],
        system_prompt: Optional[str] = None,
        add_generation_prompt: bool = False
    ) -> torch.Tensor:
        """
        Process only NEW messages and add their tokens.
        Returns input_ids tensor for the full conversation.

        Args:
            all_messages: Complete message history (including old messages)
            system_prompt: Optional system prompt (processed once at start)
            add_generation_prompt: If True, add <|im_start|>assistant\n at the end

        Returns:
            input_ids tensor for generation
        """
        # Check if system prompt changed (should only happen at start)
        if system_prompt != self.system_prompt and len(self.tokens) == 0:
            self.system_prompt = system_prompt
            if system_prompt:
                # Tokenize system message
                self._add_message_tokens(ChatMessage(role="system", content=system_prompt))

        # Find new messages we haven't processed yet
        new_messages = all_messages[len(self.processed_messages):]

        # Tokenize and add each new message
        for msg in new_messages:
            # Increment turn at the start of each user message
            # This way interruptions won't break turn counting
            if msg.role == "user":
                self.current_turn_id += 1

            self._add_message_tokens(msg)
            self.processed_messages.append(msg)

        # Add generation prompt if requested (for starting Qwen response)
        if add_generation_prompt and len(all_messages) > 0:
            # Set role to Qwen for generation prompt
            self.current_message_role = "Qwen"

            # Add the start of Qwen response: <|im_start|>Qwen\n
            prompt_text = "<|im_start|>Qwen\n"
            prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)

            # Add these as temporary tokens (they get replaced by actual generation)
            for token_id in prompt_ids:
                token_text = self.tokenizer.decode([token_id])
                token_text = ''.join(char for char in token_text if ord(char) >= 32 or char in '\n\t')

                token_obj = TokenAttention(
                    token=token_text,
                    token_id=token_id,
                    position=len(self.tokens),
                    attention_score=1.0,
                    turn_id=self.current_turn_id,
                    message_role=self.current_message_role,
                    sentence_id=self.current_sentence_id,
                    line_id=self.current_line_id
                )
                self.tokens.append(token_obj)

                # Update counters like in other methods
                if '\n' in token_text:
                    self.current_line_id += 1
                    self.current_sentence_id += 1

        # Build input_ids from all tokens
        input_ids = torch.tensor([[t.token_id for t in self.tokens]])

        logger.info(f"ConversationState: {len(self.tokens)} total tokens, "
                   f"added {len(new_messages)} new messages")

        return input_ids

    def _segment_text(self, text: str) -> List[Tuple[int, int, str]]:
        """
        Segment text into sentences and lines for grouping.

        Returns:
            List of (sentence_id, line_id, sentence_text) tuples
        """
        segments = []
        lines = text.split('\n')

        sentence_id = 0
        for line_id, line in enumerate(lines):
            if not line.strip():
                # Empty line - keep for structure but don't increment sentence
                continue

            # Simple sentence splitting on . ! ? followed by space or end
            # This is intentionally simple - can be improved with nltk/spacy later
            import re
            sentence_pattern = r'[.!?]+(?:\s+|$)'
            sentence_parts = re.split(sentence_pattern, line)

            for part in sentence_parts:
                if part.strip():
                    segments.append((sentence_id, line_id, part.strip()))
                    sentence_id += 1

            # If no sentences found (no punctuation), treat whole line as one sentence
            if not any(part.strip() for part in sentence_parts):
                segments.append((sentence_id, line_id, line.strip()))
                sentence_id += 1

        return segments

    def _is_special_token(self, token_text: str, token_id: int) -> bool:
        """
        Check if a token should be pinned at brightness 1.0.

        Special tokens preserve conversation structure and should never decay or be pruned.
        These include chat format markers (<|im_start|>, <|im_end|>) and role names.

        Args:
            token_text: Decoded token text
            token_id: Token ID from tokenizer

        Returns:
            True if token should be pinned
        """
        # Check if token contains any special strings
        for special in self.special_token_strings:
            if special in token_text:
                return True

        # Check against tokenizer's special token IDs
        if hasattr(self.tokenizer, 'all_special_ids'):
            if token_id in self.tokenizer.all_special_ids:
                return True

        # Check specific Qwen special tokens
        if hasattr(self.tokenizer, 'im_start_id') and token_id == self.tokenizer.im_start_id:
            return True
        if hasattr(self.tokenizer, 'im_end_id') and token_id == self.tokenizer.im_end_id:
            return True

        return False

    def _add_message_tokens(self, message: ChatMessage):
        """Tokenize a single message and add to token list"""
        # Update current role for this message
        self.current_message_role = message.role

        # Format message using the model's chat format manually
        # For Qwen: <|im_start|>role\ncontent<|im_end|>\n
        # For other models: fallback to simple format

        # Check if this is a Qwen model (uses <|im_start|> tokens)
        if hasattr(self.tokenizer, 'im_start_id') or '<|im_start|>' in str(self.tokenizer.chat_template):
            # Qwen format: <|im_start|>role\ncontent<|im_end|>\n
            formatted = f"<|im_start|>{message.role}\n{message.content}<|im_end|>\n"
        else:
            # Fallback: simple format
            formatted = f"{message.role}: {message.content}\n"

        # Tokenize the formatted message
        token_ids = self.tokenizer.encode(formatted, add_special_tokens=False)

        # Create token objects (fail bright: start at 1.0)
        for token_id in token_ids:
            token_text = self.tokenizer.decode([token_id])
            # Remove control characters
            token_text = ''.join(char for char in token_text if ord(char) >= 32 or char in '\n\t')

            position = len(self.tokens)

            # Check if this is a special token that should be pinned
            is_pinned = self._is_special_token(token_text, token_id)

            token_obj = TokenAttention(
                token=token_text,
                token_id=token_id,
                position=position,
                attention_score=1.0,  # FAIL BRIGHT: Start at maximum
                turn_id=self.current_turn_id,
                message_role=self.current_message_role,
                sentence_id=self.current_sentence_id,
                line_id=self.current_line_id,
                pinned=is_pinned  # Pin special tokens
            )
            self.tokens.append(token_obj)

            # Update sentence/line counters AFTER assigning token
            # This way punctuation ends the current sentence, not starts the next
            if '\n' in token_text:
                self.current_line_id += 1
                # Newline can also end a sentence
                self.current_sentence_id += 1
            elif any(punct in token_text for punct in ['.', '!', '?']):
                self.current_sentence_id += 1

    def add_generated_token(self, token_text: str, token_id: int) -> TokenAttention:
        """Add a newly generated token to the conversation"""
        position = len(self.tokens)

        # Check if this is a special token that should be pinned
        is_pinned = self._is_special_token(token_text, token_id)

        token_obj = TokenAttention(
            token=token_text,
            token_id=token_id,
            position=position,
            attention_score=1.0,  # FAIL BRIGHT
            turn_id=self.current_turn_id,
            message_role="Qwen",  # Generated tokens are always Qwen
            sentence_id=self.current_sentence_id,
            line_id=self.current_line_id,
            pinned=is_pinned  # Pin special tokens
        )
        self.tokens.append(token_obj)

        # Update counters AFTER assigning token (so punctuation ends current sentence)
        if '\n' in token_text:
            self.current_line_id += 1
            # Newline can also end a sentence
            self.current_sentence_id += 1
        elif any(punct in token_text for punct in ['.', '!', '?']):
            self.current_sentence_id += 1

        return token_obj

    def mark_assistant_response_complete(self, generated_text: str):
        """
        Mark the Qwen response as processed to avoid re-tokenization.

        Call this after generation completes with the full generated text.
        This prevents the frontend's Qwen message from being re-tokenized.

        Args:
            generated_text: The complete generated Qwen response
        """
        qwen_message = ChatMessage(role="Qwen", content=generated_text)
        self.processed_messages.append(qwen_message)
        logger.info(f"Marked Qwen response as processed ({len(generated_text)} chars)")

    def get_input_ids(self) -> torch.Tensor:
        """Rebuild input_ids from token list (excluding deleted tokens)"""
        active_tokens = [t for t in self.tokens if not t.deleted]
        return torch.tensor([[t.token_id for t in active_tokens]])

    def update_attention_scores(self, updated_tokens: List[TokenAttention]):
        """
        Update attention scores in our token list from the attention tracker.

        The AttentionTracker computes updated scores during generation, but we need
        to sync them back to ConversationState for API queries.

        Args:
            updated_tokens: List of tokens with updated attention scores from tracker
        """
        for updated_token in updated_tokens:
            pos = updated_token.position
            if pos < len(self.tokens):
                # Update only the attention score and raw_attention, preserve everything else
                self.tokens[pos] = TokenAttention(
                    token=self.tokens[pos].token,
                    token_id=self.tokens[pos].token_id,
                    position=self.tokens[pos].position,
                    attention_score=updated_token.attention_score,  # UPDATED
                    raw_attention=updated_token.raw_attention,  # UPDATED
                    turn_id=self.tokens[pos].turn_id,
                    message_role=self.tokens[pos].message_role,
                    sentence_id=self.tokens[pos].sentence_id,
                    line_id=self.tokens[pos].line_id,
                    pinned=self.tokens[pos].pinned,
                    deleted=self.tokens[pos].deleted  # Preserve soft-delete flag
                )

    def prune_sentence(self, turn_id: int, sentence_id: int, message_role: str) -> int:
        """
        Soft-delete all tokens in a sentence by marking them as deleted.

        Deleted tokens remain in the list (preserving position numbering) but are
        filtered out during context reconstruction and attention tracking.

        Args:
            turn_id: Turn number
            sentence_id: Sentence number within that turn
            message_role: Message role (user/Qwen/system)

        Returns:
            Number of tokens deleted
        """
        count = 0
        for token in self.tokens:
            if (token.turn_id == turn_id and
                token.sentence_id == sentence_id and
                token.message_role == message_role and
                not token.deleted):  # Don't double-count already deleted
                token.deleted = True
                count += 1

        logger.info(f"Pruned sentence (turn={turn_id}, sent={sentence_id}, role={message_role}): {count} tokens")
        return count

    def get_active_token_count(self) -> int:
        """Count non-deleted tokens"""
        return sum(1 for t in self.tokens if not t.deleted)

    def reset(self):
        """Clear all conversation state"""
        self.tokens = []
        self.processed_messages = []
        self.system_prompt = None
        self.current_turn_id = 0
        self.current_message_role = "user"
        self.current_sentence_id = 0
        self.current_line_id = 0


class TextGenerator:
    """
    Handles text generation with attention tracking.

    Loads HuggingFace models and generates text while extracting
    and tracking attention weights at each generation step.
    """

    def __init__(self):
        self.model = None
        self.tokenizer = None
        # Force to cuda:0 (4090) instead of splitting across GPUs
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.current_model_name = None
        self.attention_tracker = None  # Persistent tracker across turns
        self.conversation_state = None  # Token dictionary - the single source of truth

        logger.info(f"TextGenerator initialized with device: {self.device}")

    def load_model(self, model_name: str):
        """Load a HuggingFace model and tokenizer"""
        if self.current_model_name == model_name and self.model is not None:
            logger.info(f"Model {model_name} already loaded")
            return

        logger.info(f"Loading model: {model_name}")

        try:
            # Load in bfloat16 without quantization - quantization breaks attention extraction
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,  # Use bfloat16 for efficiency
                output_attentions=True,  # Critical: enable attention output
                device_map={"": self.device},  # Force to cuda:0
            )
            self.model.eval()

            # Set pad token if not defined
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Create fresh conversation state for this model
            self.conversation_state = ConversationState(self.tokenizer)

            self.current_model_name = model_name

            # Log memory usage if CUDA
            if "cuda" in self.device:
                allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
                reserved = torch.cuda.memory_reserved(0) / 1024**3    # GB
                logger.info(f"Model {model_name} loaded successfully")
                logger.info(f"VRAM: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
                logger.info(f"Using bfloat16 precision (quantization disabled for attention compatibility)")
            else:
                logger.info(f"Model {model_name} loaded successfully")

        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            raise

    def _offload_kv_cache_to_cpu(self, past_key_values):
        """
        Offload KV cache from GPU to CPU to save VRAM.

        Args:
            past_key_values: Tuple of (key, value) tensors per layer

        Returns:
            CPU-offloaded KV cache tuple
        """
        if past_key_values is None:
            return None

        # Move each layer's KV cache to CPU
        cpu_kv_cache = tuple(
            tuple(kv.cpu() for kv in layer_kv)
            for layer_kv in past_key_values
        )
        return cpu_kv_cache

    def _load_kv_cache_to_gpu(self, past_key_values):
        """
        Load KV cache from CPU back to GPU for next forward pass.

        Args:
            past_key_values: CPU-stored tuple of (key, value) tensors

        Returns:
            GPU-loaded KV cache tuple
        """
        if past_key_values is None:
            return None

        # Move each layer's KV cache back to GPU
        gpu_kv_cache = tuple(
            tuple(kv.to(self.device) for kv in layer_kv)
            for layer_kv in past_key_values
        )
        return gpu_kv_cache

    def format_chat(self, messages: List[ChatMessage], system_prompt: str = None) -> str:
        """
        DEPRECATED: Use ConversationState.add_new_messages() instead.

        This method is kept for backward compatibility but is no longer used.
        The new architecture maintains a token dictionary instead of formatting text.

        Args:
            messages: List of chat messages (user/Qwen exchanges)
            system_prompt: Optional system prompt to prepend
        """
        # Convert to format expected by apply_chat_template
        chat_messages = []

        # Add system message at the beginning if provided
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})

        # Add user/Qwen messages
        # Note: Convert "Qwen" role to "assistant" for model compatibility
        chat_messages.extend([
            {"role": "assistant" if msg.role == "Qwen" else msg.role, "content": msg.content}
            for msg in messages
        ])

        # Try to use the tokenizer's chat template
        if hasattr(self.tokenizer, 'apply_chat_template') and self.tokenizer.chat_template:
            try:
                # add_generation_prompt=True adds the assistant prefix automatically
                formatted = self.tokenizer.apply_chat_template(
                    chat_messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                return formatted
            except Exception as e:
                logger.warning(f"Failed to apply chat template: {e}, using fallback")

        # Fallback to simple format
        formatted = ""
        if system_prompt:
            formatted += f"System: {system_prompt}\n\n"
        for msg in messages:
            if msg.role == "user":
                formatted += f"User: {msg.content}\n"
            elif msg.role == "Qwen":
                formatted += f"Qwen: {msg.content}\n"
        formatted += "Qwen:"
        return formatted

    def generate_streaming(
        self,
        messages: List[ChatMessage],
        gen_config: GenerationConfig,
        attn_config: AttentionConfig,
        system_prompt: str = None
    ) -> Generator[GenerationStep, None, None]:
        """
        Generate text with streaming, yielding attention data at each step.

        Uses ConversationState to maintain token dictionary across turns.
        Tokenizes only NEW messages, never retokenizes.

        Args:
            messages: Conversation history
            gen_config: Generation parameters
            attn_config: Attention tracking parameters
            system_prompt: Optional system prompt to set AI behavior

        Yields:
            GenerationStep objects containing token and attention data
        """
        # Ensure model is loaded
        self.load_model(gen_config.model_name)

        # Clear CUDA cache before generation to prevent memory buildup
        if "cuda" in self.device:
            torch.cuda.empty_cache()

        # Use ConversationState to handle tokenization (tokenize only NEW messages)
        # Add generation prompt to signal the model to start generating as assistant
        input_ids = self.conversation_state.add_new_messages(
            messages,
            system_prompt,
            add_generation_prompt=True
        ).to(self.device)
        attention_mask = torch.ones_like(input_ids)

        logger.info(f"Input tokens: {input_ids.shape[1]}, max_length: {gen_config.max_length}")

        # Create or reuse attention tracker (persists across conversation turns)
        if self.attention_tracker is None:
            self.attention_tracker = AttentionTracker(attn_config)

        # CRITICAL: Update tracker config on each generation
        # User may have changed settings (decay rate, etc.) in the UI
        self.attention_tracker.config = attn_config
        tracker = self.attention_tracker

        # Sync conversation state tokens with attention tracker
        # The tracker needs to know about all tokens for attention computation
        tracker.sync_with_conversation_state(self.conversation_state.tokens)

        # Log memory-saving features being used
        if gen_config.offload_kv_cache:
            logger.warning("KV cache CPU offloading requested but disabled - incompatible with transformers Cache API")

        # Generation loop - NO KV caching to avoid corruption with attention extraction
        logger.info("KV caching disabled - passing full sequence each step for attention compatibility")
        all_input_ids = input_ids
        step = 0
        generated_text = ""  # Track generated text to mark as processed

        for _ in range(gen_config.max_length):
            # Forward pass WITHOUT KV caching (use_cache=False)
            # Pass full sequence each time to avoid attention extraction bugs
            with torch.no_grad():
                outputs = self.model(
                    input_ids=all_input_ids,
                    attention_mask=attention_mask,
                    past_key_values=None,  # Don't use KV cache
                    use_cache=False,  # Disable caching
                    output_attentions=True,
                )

            # Get next token logits
            next_token_logits = outputs.logits[:, -1, :]

            # Debug: check if logits are reasonable
            if step == 0:
                top5_values, top5_indices = torch.topk(next_token_logits[0], 5)
                logger.info(f"Top 5 logits before processing: {[(idx.item(), val.item()) for idx, val in zip(top5_indices, top5_values)]}")

            # Apply temperature
            next_token_logits = next_token_logits / gen_config.temperature

            # Apply top-k filtering
            if gen_config.top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, gen_config.top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')

            # Apply top-p (nucleus) filtering
            if gen_config.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > gen_config.top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_token_logits[:, indices_to_remove] = float('-inf')

            # Ban special chat format tokens to prevent model from generating fake conversation
            if hasattr(self.tokenizer, 'im_start_id'):
                # Qwen models have im_start_id and im_end_id
                next_token_logits[:, self.tokenizer.im_start_id] = float('-inf')
                if hasattr(self.tokenizer, 'im_end_id'):
                    next_token_logits[:, self.tokenizer.im_end_id] = float('-inf')

            # Sample or greedy
            if gen_config.do_sample:
                probs = torch.softmax(next_token_logits, dim=-1)

                # Safety check for inf/nan values
                if torch.isnan(probs).any() or torch.isinf(probs).any():
                    logger.error("Found inf/nan in probabilities, using greedy")
                    # Fallback to greedy if probabilities are invalid
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                else:
                    # Debug first few samples
                    if step < 3:
                        top5_probs, top5_idx = torch.topk(probs[0], 5)
                        logger.info(f"Step {step} top 5 probs: {[(idx.item(), prob.item()) for idx, prob in zip(top5_idx, top5_probs)]}")
                    next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            if step < 3:
                logger.info(f"Step {step} selected token: {next_token[0, 0].item()}")

            # Decode token
            next_token_id = next_token[0, 0].item()

            # Check for EOS or stop tokens BEFORE decoding
            if next_token_id == self.tokenizer.eos_token_id:
                logger.info(f"Hit EOS token (id={next_token_id}), stopping generation")
                break

            # Log if we get token ID 0 (usually indicates a problem)
            if next_token_id == 0:
                logger.error(f"Generated token ID 0 at step {step} - this usually indicates a sampling issue!")
                # Don't skip it for now, let's see what it decodes to

            # Decode the token
            next_token_text = self.tokenizer.decode([next_token_id], skip_special_tokens=False)

            # Clean the token text to ensure JSON compatibility
            # Remove null bytes, replacement chars, and other control characters
            next_token_text = ''.join(char for char in next_token_text if ord(char) >= 32 or char in '\n\t')

            logger.info(f"Generated token {step}: id={next_token_id}, text={repr(next_token_text)}")

            # Check for other common stop tokens (like <|im_end|> for Qwen)
            # Also stop on <|im_start|> to prevent model from generating fake user turns
            if next_token_text.strip() in ['<|im_start|>', '<|im_end|>', '<|endoftext|>', '</s>', '<|end|>']:
                logger.info(f"Hit stop token '{next_token_text}', stopping generation")
                # If <|im_start|> slipped through, it means the banning didn't work
                if '<|im_start|>' in next_token_text:
                    logger.warning(f"Model generated <|im_start|> token (id={next_token_id}) despite banning attempt")
                break

            # Add generated token to conversation state
            token_obj = self.conversation_state.add_generated_token(next_token_text, next_token_id)

            # Track generated text for marking as processed
            generated_text += next_token_text

            # Update attention tracker with current step's attention
            generation_step = tracker.update_attention(
                attentions=outputs.attentions,
                token_obj=token_obj,
                step=step,
                conversation_tokens=self.conversation_state.tokens
            )

            # Sync updated attention scores back to ConversationState
            # This ensures API endpoints reading conversation_state.tokens get current scores
            self.conversation_state.update_attention_scores(generation_step.context_attentions)

            yield generation_step

            # Update for next iteration - append new token to full sequence
            all_input_ids = torch.cat([all_input_ids, next_token], dim=-1)
            attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=self.device)], dim=-1)

            step += 1

            # Clear CUDA cache periodically to prevent fragmentation
            if step % 10 == 0 and "cuda" in self.device:
                torch.cuda.empty_cache()

        # Mark the assistant response as processed to prevent re-tokenization
        if generated_text:
            self.conversation_state.mark_assistant_response_complete(generated_text)

    def generate_complete(
        self,
        messages: List[ChatMessage],
        gen_config: GenerationConfig,
        attn_config: AttentionConfig,
        system_prompt: str = None
    ) -> Tuple[str, List[GenerationStep]]:
        """
        Generate complete response (non-streaming) and return full generation history.

        Args:
            messages: Conversation history
            gen_config: Generation parameters
            attn_config: Attention tracking parameters
            system_prompt: Optional system prompt to set AI behavior

        Returns:
            Tuple of (generated_text, generation_steps)
        """
        steps = []
        generated_text = ""

        for step in self.generate_streaming(messages, gen_config, attn_config, system_prompt):
            steps.append(step)
            generated_text += step.new_token.token

        return generated_text.strip(), steps
