# CLAUDE.md - Attention Heatmap Project

This file provides guidance to Claude Code when working with the Attention Heatmap project.

## Project Overview

**Attention Heatmap** ("Halo Weave") is an experimental tool for visualizing transformer attention patterns in real-time during text generation. The goal is to track which tokens in conversation history receive attention across multiple turns, helping understand what information language models find valuable.

**Critical Design Philosophy**: This is an experimental research tool for testing attention visualization theories. Avoid "clever" math or hidden transformations - expose all parameters as user-configurable settings so the user can experiment and learn.

## Architecture

### Backend (FastAPI + PyTorch + Transformers)
- **Location**: `backend/`
- **Stack**: FastAPI, PyTorch, HuggingFace Transformers, WebSockets
- **Entry Point**: `main.py`
- **Server**: `http://0.0.0.0:8000`

**Key Components**:
- `services/text_generator.py` - Model loading and token-by-token generation with attention extraction
- `services/attention_tracker.py` - Attention aggregation, decay, and accumulation tracking
- `routes/chat.py` - WebSocket endpoint for streaming generation
- `models/config.py` - Pydantic models for configuration

### Frontend (Vanilla JS)
- **Location**: `frontend/`
- **Stack**: Vanilla JavaScript (ES6 modules), WebSocket client
- **Entry Point**: `public/index.html`
- **Dev Server**: Separate web server (not included in backend)

**Key Components**:
- `src/components/chat.js` - Main chat interface controller
- `src/components/heatmap.js` - Token visualization with color-coded attention
- `src/services/api.js` - WebSocket and REST API client

## Critical Technical Decisions

### 1. Token Dictionary Architecture (CORE DESIGN)

**Every chat app maintains two copies of conversation context:**
1. **Plain text representation** - for display and history
2. **KV cache** - tokenized, for model inference

**We replace the plain text with a token dictionary** to store metadata about each token:

```python
# Each token is an object with full metadata
token = {
    "text": "Good",           # Display text
    "token_id": 9707,         # Tokenizer ID
    "position": 42,           # Absolute position in conversation
    "attention_score": 0.67   # Accumulated brightness (0.0-1.0)
}
```

**Key Principles:**
- **Tokenize once, never retokenize**: When a message enters the conversation, tokenize it ONCE and store the token objects
- **Deterministic tokenizer**: Text from the past doesn't change, tokenization is deterministic
- **Fail bright**: New tokens start at brightness 1.0 (not 0.0). If we don't know a token's attention, assume maximum.
- **Graceful degradation**: If context is lost or edited, everything goes white (1.0) and fades back down as attention is recomputed
- **Single source of truth**: The token dictionary IS the conversation. We can rebuild input_ids, display text, or KV cache from it.

**Why This Matters:**
- No guessing about token positions
- No retokenization errors
- No fragile token matching heuristics
- Complete control over every token's lifecycle
- Can implement features like context editing, token filtering, or attention replay

**Implementation:** `ConversationState` class in `text_generator.py` maintains the master token list and handles incremental tokenization of new messages.

### 2. Attention Extraction (CORE REQUIREMENT)
- **Must extract attention at every generation step** - this is the whole point of the project
- Model must be loaded with `output_attentions=True`
- Attention extraction is NOT compatible with 4-bit quantization (causes NaN/Inf in sampling)
- Current approach: **bfloat16 precision** for memory efficiency while maintaining attention compatibility

### 3. KV Cache Disabled
- KV caching is disabled (`use_cache=False`) to avoid numerical instability
- Full sequence is passed at each step for attention compatibility
- This trades generation speed for reliable attention extraction

### 4. Memory Management
- Using bfloat16 instead of quantization: ~14GB VRAM for 7B models vs ~5GB with 4-bit
- 14B model requires ~28GB VRAM (won't fit on 24GB RTX 4090 in bfloat16)
- Stick with 7B models for this GPU configuration

### 5. Cross-Turn Attention Accumulation
- **AttentionTracker persists across conversation turns** in `text_generator.py`
- Attention scores accumulate when the model looks at the same tokens across multiple turns
- New tokens start at brightness 1.0 ("fail bright" - we assume maximum attention until proven otherwise)
- Example: If "Good evening" is in turn 1 and model attends to it in turn 2, scores accumulate
- Call `/api/reset_tracker` or click "Clear Chat" to reset accumulated attention

### 6. Normalization Strategy
- **Min-max normalization**: Brightest token always shows as 1.0, dimmest as 0.0 within current view
- This is intentionally simple - no hidden scaling or transformations
- Boost multiplier and scaling modes are exposed as user settings for experimentation

## Running the Project

### Backend Setup
```bash
cd backend/
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
python main.py  # Runs on port 8000
```

### Frontend Setup
Use any static file server in the `frontend/` directory:
```bash
cd frontend/
python -m http.server 8080  # or any web server
```
Then open `http://localhost:8080/public/index.html`

## Key Configuration Options

### Generation Settings (UI)
- **Model**: HuggingFace model identifier (default: Qwen2.5-7B-Instruct)
- **Max Length**: Maximum tokens to generate (10-512)
- **Temperature**: Sampling temperature (0.1-2.0)
- **Top-P**: Nucleus sampling threshold (0.0-1.0)
- **System Prompt**: Custom system message to set AI behavior

### Attention Settings (UI)
- **Decay Mode**:
  - `additive` (default) - Accumulate attention, subtract fixed decay each step
  - `none` - Show only current step's attention
  - `exponential` - Exponential time-based decay
  - `linear` - Linear time-based decay
  - `recency_weighted` - Weight recent tokens more heavily
- **Decay Rate**: Amount of decay per step (0.0001-0.01 for additive)
- **Aggregation Mode**: How to combine attention across layers/heads (mean, max, last_layer, weighted_layers)
- **Normalize**: Whether to normalize scores to [0,1] for visualization
- **Scaling Mode**: Visual scaling (linear, log, power, percentile)
- **Scaling Factor**: Sensitivity for power/percentile modes (0.5-5.0)
- **Boost Multiplier**: Direct multiplier before normalization (1-100) - higher = more contrast

## Common Issues and Solutions

### Issue: OOM (Out of Memory) Errors
- **Symptom**: CUDA out of memory during model loading or generation
- **Solution**:
  - Stick with 7B models (14B won't fit in bfloat16 on 24GB GPU)
  - Kill all Python processes and restart: `pkill -9 -f "python main.py"`
  - Check VRAM: `nvidia-smi`

### Issue: NaN/Inf in Sampling (Excessive "!" tokens)
- **Symptom**: Every other token is "!" (token ID 0), logs show NaN/Inf in probabilities
- **Cause**: 4-bit quantization is incompatible with attention extraction
- **Solution**: Ensure using bfloat16, not quantization (check `text_generator.py:49`)

### Issue: Token Duplication in Heatmap (FIXED)
- **Symptom**: Conversation history appears duplicated in the token visualization
- **Cause**: Tracker was re-adding all tokens from prompt on each turn
- **Solution**: Tracker now only adds NEW tokens beyond existing count (fixed in `text_generator.py:200-216`)
- **Status**: Fixed - tokens are tracked once, attention accumulates across turns

### Issue: All Tokens Same Brightness
- **Symptom**: Min-max normalization makes everything look similar
- **Solution**: This is expected behavior - normalization shows relative differences
- **Tuning**: Increase boost_multiplier or adjust scaling_mode to expand visible range
- **Understanding**: Raw scores ARE accumulating, normalization just compresses them visually

## API Endpoints

### REST Endpoints
- `GET /api/health` - Health check, returns model status
- `POST /api/load_model?model_name={name}` - Pre-load a model
- `POST /api/generate` - Non-streaming generation (returns complete response)
- `POST /api/reset_tracker` - Clear accumulated attention history across turns

### WebSocket Endpoint
- `WS /api/ws/generate` - Streaming generation with real-time attention updates
  - Receives: `GenerationRequest` JSON
  - Sends: Stream of `GenerationStep` JSON objects with token and attention data
  - Sends: `{"type": "done"}` when complete

## Development Guidelines

### When Adding Features
1. **Expose as user settings** - Don't hide behavior behind automatic adjustments
2. **Keep normalization simple** - User should see what's actually happening
3. **Document in UI** - Add tooltips or help text for complex settings
4. **Test with attention enabled** - Always verify `output_attentions=True` works

### When Debugging
1. Check server logs for attention extraction errors
2. Verify tracker persists across turns (not recreated) and only adds new tokens
3. Check normalization isn't hiding accumulated attention patterns
4. Test with simple inputs first (short prompts, few turns)

### When Optimizing
- **Don't sacrifice attention extraction** - it's the core feature
- Memory optimizations must maintain attention compatibility
- Generation speed is secondary to attention quality
- Document any tradeoffs clearly

## Model Compatibility

### Tested Models (7B class)
- ✅ Qwen/Qwen2.5-7B-Instruct (recommended)
- ✅ Qwen/Qwen2.5-14B-Instruct (requires >24GB VRAM)
- ✅ mistralai/Mistral-7B-Instruct-v0.3
- ✅ meta-llama/Llama-3.2-3B-Instruct

### Model Requirements
- Must support HuggingFace Transformers `AutoModelForCausalLM`
- Must output attention tensors (`output_attentions=True`)
- Should have chat template support (or falls back to simple format)

## CRITICAL: Attention Aggregation Needs Complete Refactor

**Status**: ⚠️ BROKEN - Base generation works, attention visualization is fundamentally wrong

**What Works:**
- ✅ Token dictionary architecture (no duplication)
- ✅ ConversationState (single source of truth)
- ✅ Cross-turn tokenization (no retokenization)
- ✅ Model generation and streaming

**What's Broken:**
- ❌ Attention score accumulation across generations
- ❌ Brightness visualization (tokens drop to ~0.07 immediately)
- ❌ Decay mechanisms (unclear if working at all)
- ❌ Normalization (may be hiding actual attention patterns)

**Current Behavior (WRONG):**
1. New token appears at brightness 1.0 (correct - fail bright)
2. Previous token immediately drops to ~0.07 (WRONG - should accumulate or decay slowly)
3. Unclear if attention from turn N+1 adds to attention from turn N
4. Tokens stay dim once they drop (no recovery even with high attention)

**Root Cause:**
The entire `AttentionTracker.update_attention()` and aggregation logic needs to be rewritten from scratch. Current implementation:
- Mixes time-based decay with generation-based decay
- Unclear what `attention_scores` represents (raw? normalized? aggregated?)
- Decay modes may not be working correctly
- Min-max normalization may be compressing all values to near-zero

**Requirements for Refactor:**

1. **Clear Data Flow:**
   ```
   Raw Attention Tensor (from model)
     ↓
   Aggregate across layers/heads (mean/max/weighted)
     ↓
   Update cumulative scores per token
     ↓
   Apply decay (if enabled)
     ↓
   Normalize for visualization (optional)
   ```

2. **Generation-by-Generation Accumulation:**
   - Token at position P gets attention in generation G1: score = A1
   - Same token gets attention in generation G2: score = A1 + A2 (or A1 * decay + A2)
   - Brightness should reflect accumulated attention over all generations
   - Tokens attended to more frequently should stay brighter longer

3. **Fail Bright Principle:**
   - New tokens: brightness = 1.0 (we don't know their importance yet)
   - First attention update: brightness = actual_attention (now we know)
   - Subsequent updates: brightness = accumulated_attention ± decay

4. **Decay Strategies (User Configurable):**
   - `none`: No decay, show raw accumulated attention
   - `linear`: Subtract fixed amount per generation
   - `exponential`: Multiply by decay factor per generation
   - `additive`: Add new attention, subtract decay (current default)
   - `recency_weighted`: Recent attention weighted more heavily

5. **Transparency:**
   - User should be able to see RAW scores (before normalization)
   - User should be able to see NORMALIZED scores (for visualization)
   - User should understand what each decay mode does
   - No hidden transformations or "clever" math

6. **Testing Approach:**
   - Create simple 3-turn conversation
   - Token "Hello" at position 0
   - Log raw attention for "Hello" at each generation step
   - Verify accumulation/decay matches expected behavior
   - User should be able to predict brightness from attention values

**Action Items:**
1. Add logging to show raw attention values at each step
2. Test accumulation manually (turn off normalization, check raw scores)
3. Rewrite `update_attention()` with clear, documented steps
4. Add unit tests for accumulation and decay logic
5. Expose raw scores in UI for debugging

**DO NOT "fix" the current code - it needs a complete architectural rethink.**

## Known Limitations

1. **No quantization support** - 4-bit/8-bit quantization breaks attention extraction
2. **No KV caching** - Disabled for attention compatibility (slower generation)
3. **Single GPU only** - Forces cuda:0, no multi-GPU support
4. **Memory intensive** - bfloat16 uses ~2x memory of quantized models
5. **Min-max normalization** - Hides absolute accumulation values (by design for visual clarity)

## Future Improvements (Ideas)

- Optional absolute score display (raw numbers alongside colors)
- Attention heatmap export (JSON, CSV)
- Multiple normalization strategies (global vs local)
- Attention pattern analysis (which tokens attended to which)
- Historical attention tracking across sessions

---

**Last Updated**: 2025-10-31
**GPU Tested On**: NVIDIA RTX 4090 (24GB VRAM)
**Python Version**: 3.12
**CUDA Version**: 12.8
