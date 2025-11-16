# CLAUDE.md - Attention Heatmap Project

This file provides guidance to Claude Code when working with the Attention Heatmap project.

## Project Status: Reference Implementation

**⚠️ THIS IS A REFERENCE/MODEL PROJECT**

This is the **V1 proof of concept** using PyTorch for inference. It successfully demonstrates attention-based context pruning and serves as the reference implementation for the architecture.

**Active development has moved to**: [Halo Weave V2](https://github.com/RecursiveRabbit/halo_weave) - Pure frontend edition using KoboldCPP

**This repository is preserved as**:
- Working proof of concept for attention extraction with PyTorch
- Reference for attention tracking algorithms and token dictionary architecture
- Testing ground for new attention visualization techniques
- Educational resource for understanding the full pipeline

## Project Overview

**Attention Heatmap** is an experimental tool for visualizing transformer attention patterns in real-time during text generation. The goal is to track which tokens in conversation history receive attention across multiple turns, helping understand what information language models find valuable.

**Repository**: https://github.com/RecursiveRabbit/attention_heatmap

**Critical Design Philosophy**: This is an experimental research tool for testing attention visualization theories. Avoid "clever" math or hidden transformations - expose all parameters as user-configurable settings so the user can experiment and learn.

## Model Switching & CUDA Memory Management

**Problem**: Loading multiple models in sequence causes CUDA OOM errors because models aren't unloaded before new ones are loaded.

**Solution**: Automatic backend restart on model change (implemented 2025-11-13)

### How It Works:
1. User changes model in UI dropdown
2. Frontend calls `/api/restart` endpoint (NOT `/api/load_model`)
3. Backend gracefully shuts down via SIGTERM
4. Supervisor script (`run_supervised.sh`) detects exit and restarts backend
5. CUDA memory is fully freed, new model can load cleanly
6. Frontend waits up to 10 seconds for backend to come back online
7. WebSocket reconnects automatically

### Key Files:
- `backend/routes/chat.py:212-231` - `/api/restart` endpoint
- `backend/run_supervised.sh` - Supervisor that auto-restarts backend
- `frontend/src/services/api.js:259-283` - `restartServer()` method
- `frontend/src/components/chat.js:136-170` - Model change handler
- `frontend/server.py` - Development server with no-cache headers (prevents stale JS)

### Important Notes:
- Uvicorn runs with `reload=False` (supervisor handles restarts)
- Browser caching can prevent new code from loading - use `Ctrl+Shift+R` for hard refresh
- Frontend server (`server.py`) adds no-cache headers to prevent JS caching during development
- Old `start.sh` now uses `run_supervised.sh` instead of directly running `python main.py`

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
- `GET /api/sentence_brightness` - Get all sentences ordered by brightness for pruning analysis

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

## Attention Tracking: Working as Designed ✅

**Status**: ✅ WORKING - Fixed 2025-11-01

**What Works:**
- ✅ Token dictionary architecture (no duplication)
- ✅ ConversationState (single source of truth)
- ✅ Cross-turn tokenization (no retokenization)
- ✅ Model generation and streaming
- ✅ Attention score accumulation across generations
- ✅ Brightness visualization (new tokens bright, old tokens decay)
- ✅ Decay mechanisms working correctly
- ✅ Fail-bright principle implemented correctly

**Key Fixes (2025-11-01):**

### 1. Fixed the "0.07 Bug" - Tokens Dropping to ~0.07 Immediately
**Root Cause**: `defaultdict` was creating new token entries with `score=0.0` instead of `1.0`

When a token was generated:
- It was created with `attention_score=1.0` ✓
- But NOT added to `attention_history` ✗
- Next step, `attention_history[position]` triggered defaultdict
- Created new entry with `score=0.0` instead of `1.0` ✗
- Token dropped from 1.0 → 0.0 + 0.07 (raw attention) = 0.07

**Fix**: Changed defaultdict initialization from `0.0` to `1.0`
```python
self.attention_history: Dict[int, Dict] = defaultdict(lambda: {
    "score": 1.0,  # All tokens start bright (fail-bright principle)
    "last_update": time.time(),
    "count": 0
})
```

### 2. Fixed Decay Not Working - Config Updates Not Applied
**Root Cause**: `AttentionTracker` was created once and reused, but config was never updated

- User changes decay rate in UI
- Frontend sends new config with request
- Backend creates tracker on first generation: `AttentionTracker(attn_config)`
- Subsequent generations reuse tracker: `if self.attention_tracker is None`
- Old config persisted, new settings ignored ✗

**Fix**: Update tracker config on every generation
```python
# Update tracker config on each generation
# User may have changed settings (decay rate, etc.) in the UI
self.attention_tracker.config = attn_config
```

### 3. Simplified Accumulation Logic
**Before**: Complex normalization, time-based decay, moving averages
**After**: Simple, predictable formula:
```python
score = old_score + new_attention - decay_rate
score = clamp(score, 0.0, 1.0)
```

Removed min-max normalization that was causing brightness collapse.

### 4. UI Improvements
- Changed decay rate from slider (max 0.01) to text input (0.0-1.0)
- Allows precise manual control
- Users can experiment with different decay rates easily

### 5. Bonus: Banned Special Chat Tokens
**Problem**: Model was generating `<|im_start|>` tokens, creating fake conversation turns

**Fix**: Ban special tokens during sampling
```python
# Ban special chat format tokens
if hasattr(self.tokenizer, 'im_start_id'):
    next_token_logits[:, self.tokenizer.im_start_id] = float('-inf')
```

**Current Behavior (CORRECT):**
1. New token appears at brightness 1.0 ✅ (fail bright)
2. Next step: 1.0 + attention - decay = brightness ✅
3. Tokens with high attention stay bright ✅
4. Tokens with low attention fade over time ✅
5. Decay rate changes take effect immediately ✅
6. Keywords stand out as bright against darkening context ✅

**Attention Flow (Simplified):**
```
Raw Attention Tensor (from model)
  ↓
Aggregate across layers/heads (mean/max/weighted/last_layer)
  ↓
Update: score = old_score + attention - decay_rate
  ↓
Clamp to [0, 1]
  ↓
Display (no normalization needed)
```

## Token Grouping for Context Pruning (WORKING)

**Status**: ✅ TESTED AND WORKING - 2025-11-02

**Goal**: Prepare for attention-based context pruning by organizing tokens into semantic groups (turns, sentences, lines). This enables intelligent deletion of low-attention context to extend effective context window.

### Architecture

**Enhanced Token Metadata** (`backend/models/config.py`):
```python
class TokenAttention:
    token: str
    token_id: int
    position: int
    attention_score: float
    # NEW: Grouping metadata
    turn_id: int          # Which conversation turn (0, 1, 2...)
    message_role: str     # "system", "user", "assistant"
    sentence_id: int      # Sentence within message
    line_id: int          # Line within message
```

**Automatic Grouping** (`backend/services/text_generator.py`):
- ConversationState automatically assigns grouping metadata during tokenization
- Sentence boundaries detected by punctuation (`.!?`) and newlines
- Turn counter increments after each assistant response
- Metadata preserved through entire attention tracking pipeline

**Pruning Analysis** (`backend/services/pruning_analyzer.py`):
- `aggregate_by_sentence()` - Aggregate attention by sentence using **MAX** (peak brightness)
- `aggregate_by_turn()` - Aggregate attention by conversation turn
- `get_prunable_sentences()` - Find sentences with uniformly low attention
- `generate_pruning_report()` - Full analysis with potential token savings

**Key Principle: MAX Aggregation**
```python
sentence_score = max(token.attention_score for token in sentence)
# Only prune if ALL tokens in sentence are dim
# A single bright token = sentence is valuable
```

**Frontend Visualization** (`frontend/src/components/heatmap.js`, `frontend/src/styles/main.css`):
- Tokens grouped by turn and sentence in UI
- Color-coded borders: green=user, blue=assistant, orange=system
- Sentence-level hover highlights
- Clean visual separation for easy scanning

### What This Enables

1. **Intelligent Pruning**: Delete entire sentences/turns where ALL tokens are uniformly dim
2. **Structure Preservation**: Never prune mid-sentence or break conversation flow
3. **Conservative Defaults**: Preserve last N turns, only remove old low-attention content
4. **Future Optimization**: Foundation for context window extension via attention-based culling

### Implementation Details & Fixes

**Turn Counting:**
- Turn increments at START of each user message (not at end of generation)
- This handles interrupted generation gracefully
- System prompt remains in turn 0

**Sentence Boundary Detection:**
- Sentence/line counters increment AFTER token assignment
- Punctuation (`.!?`) ends the current sentence, not starts the next
- State tracked via instance variables (`current_sentence_id`, `current_line_id`)
- Prevents periods appearing at start of new sentences

**Frontend Display:**
- Tokens grouped by turn and sentence in UI
- Color-coded turn borders (green=user, blue=assistant)
- Inline sentence display (no extra spacing)
- Turn headers show turn number and role

### Tested Features

- ✅ Token grouping displays correctly in frontend
- ✅ Sentence boundaries work correctly (punctuation on proper line)
- ✅ Turn increments correctly (each user+assistant pair)
- ✅ Metadata preserved through attention updates
- ⚠️ Line spacing still excessive (minor UI polish needed)
- ⏳ PruningAnalyzer not yet tested with real data

### Next Steps (After Testing)

1. Add `/api/pruning_analysis` endpoint to expose pruning recommendations
2. Implement actual pruning in ConversationState.prune_sentences()
3. Test with long conversations (1000+ tokens)
4. Measure context window extension vs attention quality trade-offs

## Distance Weighting: Filtering Local Attention (WORKING)

**Status**: ✅ WORKING - Implemented 2025-11-14

**Core Insight**: The further a token is from the generation head, the more meaningful the attention becomes. Local attention (current sentence/paragraph) is structural noise. Backward references (looking back 50+ tokens) are the signal we need.

### The Problem: Recency Bias

**Before distance weighting:**
- New tokens start at 1.0 (fail bright) and slowly decay
- Recent tokens are bright simply because they haven't decayed yet
- Old important tokens fade regardless of whether the model still references them
- Result: **Brightness = Recency**, not importance

**Example from real data:**
```
Turn 0 (system):  avg=0.071  ← Old, faded
Turn 1 (user):    avg=0.021  ← Old, faded
Turn 2 (user):    avg=0.352  ← Recent, brighter
Turn 3 (current): avg=0.846  ← New, brightest (but not necessarily important!)
```

### The Solution: Distance-Weighted Attention

**Key principle**: Only count attention from tokens that are FAR from the generation head.

```python
distance = generation_position - token_position

# Filter out local attention (structural noise)
if distance < min_distance:  # e.g., 20 tokens
    weighted_attention = 0.0  # Just decay, no accumulation
else:
    # Amplify backward references
    multiplier = log(distance) / log(scale)  # Logarithmic (recommended)
    weighted_attention = raw_attention * multiplier

updated_score = old_score + weighted_attention - decay_rate
```

**Result**: Tokens only stay bright if the model keeps looking BACK at them from distance.

### Implementation

**Backend** (`backend/services/attention_tracker.py:113-160`):
- `_calculate_distance_weight()` - Apply distance-based multiplier to raw attention
- Five modes: `none`, `threshold`, `linear`, `logarithmic`, `square_root`
- Logarithmic recommended: captures diminishing returns (100→200 tokens less significant than 10→20)

**Configuration** (`backend/models/config.py:42-65`):
```python
distance_weight_mode: DistanceWeightMode = "logarithmic"
min_distance: int = 20  # Filter local attention within 20 tokens
distance_scale: float = 10.0  # Scaling factor for multiplier
```

**Frontend Controls** (`frontend/public/index.html:122-146`):
- Distance Mode dropdown (logarithmic default)
- Min Distance slider (0-100 tokens, default 20)
- Distance Scale slider (1-100, default 10)

### Verified Results (2025-11-14)

**Test conversation**: Cookie recipe + Dexter Michigan discussion

**Prunable sentences identified** (peak brightness < 0.4):
```
- "- 1 tsp salt"           (0.370) ✓ Correct - ingredient list item
- "- 2 tsp vanilla extract" (0.371) ✓ Correct - ingredient list item
```

**High-brightness sentences preserved** (peak > 0.9):
```
- "You are Qwen, an AI participating in a research project." (0.992)
- "How can I assist you with your research..." (0.912)
- User questions and conversational anchors
```

**Keyword tracking working**: "Dexter" stayed bright throughout discussion of Dexter Michigan, while surrounding filler text faded.

**Pruning potential**: 2.3% of tokens identified as prunable at threshold 0.4 - exactly the low-value procedural content (recipe ingredients) not being referenced.

### Configuration Guidelines

**Recommended settings for pruning experiments:**
- `distance_weight_mode: "logarithmic"`
- `min_distance: 20` (filter out current sentence)
- `distance_scale: 10.0` (reasonable multiplier range)
- `decay_rate: 0.003` (slow fade, tested and working)

**For aggressive pruning:**
- Increase `min_distance` to 50+ (only count very long backward references)
- Increase `distance_scale` to amplify far lookbacks more

**For debugging:**
- Set `distance_weight_mode: "none"` to see old behavior (recency bias)
- Set `min_distance: 0` to disable filtering

### What This Enables

1. **Correct pruning targets**: Identifies procedural/filler content not being actively referenced
2. **Preserves important context**: Keywords and conversational anchors stay bright through repeated backward references
3. **Reduces recency bias**: Recent tokens must EARN their brightness through actual attention, not just newness
4. **Foundation for automatic pruning**: Ready to delete sentences with peak brightness below threshold

### Next: Automatic Pruning (TODO)

With distance weighting working, we can now implement:
1. Automatic sentence pruning when context exceeds target length
2. Replace pruned sentences with `[...]` token
3. Preserve last N turns regardless of brightness
4. Track pruning statistics (tokens saved, sentences removed)

## Known Limitations

1. **No quantization support** - 4-bit/8-bit quantization breaks attention extraction
2. **No KV caching** - Disabled for attention compatibility (slower generation)
3. **Single GPU only** - Forces cuda:0, no multi-GPU support
4. **Memory intensive** - bfloat16 uses ~2x memory of quantized models
5. **Min-max normalization** - Hides absolute accumulation values (by design for visual clarity)
6. **Context length limited** - Without pruning, limited to ~500-700 tokens before OOM

## Configuration Management (IMPORTANT)

**Status**: ✅ FIXED - 2025-11-14

**Critical File**: `backend/models/config.py`

This file contains all Pydantic configuration models and is **now properly tracked in git** (as of commit b44ba9e).

**History**: Previously, `backend/models/` was entirely gitignored (intended for model cache files). This caused `config.py` to be untracked, leading to catastrophic failures when the file was deleted. The `.gitignore` now has an exception: `!backend/models/config.py` to track this critical file while keeping model cache ignored.

**Contains**:
- Configuration models: `GenerationConfig`, `AttentionConfig`, `GenerationRequest`, `GenerationResponse`
- Data models: `ChatMessage`, `TokenAttention`, `GenerationStep`
- Enums: `DecayMode`, `AggregationMode`, `ScalingMode`, `DistanceWeightMode`

**Never delete this file** - the entire backend imports from it. If you need to test changes, copy it elsewhere or use git stash.

## Special Token Pinning (WORKING)

**Status**: ✅ IMPLEMENTED - 2025-11-14

**Goal**: Preserve conversation structure by keeping chat format markers at full brightness, ensuring pruning never breaks the turn structure.

### What Gets Pinned

**ONLY structural markers are pinned:**
- `<|im_start|>` - Chat turn start marker
- `<|im_end|>` - Chat turn end marker

**NOT pinned (fade naturally based on attention):**
- Role names: `user`, `Qwen`, `system`
- Message content tokens

### How It Works

**Token Creation** (`backend/services/text_generator.py:164-194`):
```python
def _is_special_token(self, token_text: str, token_id: int) -> bool:
    # Check against special token strings
    if token_text in ['<|im_start|>', '<|im_end|>']:
        return True
    # Check tokenizer's special token IDs
    if hasattr(self.tokenizer, 'all_special_ids'):
        if token_id in self.tokenizer.all_special_ids:
            return True
    return False
```

**Attention Tracking** (`backend/services/attention_tracker.py:247-267`):
- Pinned tokens bypass normal attention updates
- Always set to `attention_score = 1.0`
- Never decay, never affected by distance weighting
- Preserved through normalization

**Pruning Immunity**:
- No special case needed in `PruningAnalyzer`
- Pinned tokens stay at 1.0, naturally above any pruning threshold
- Clean separation of concerns: AttentionTracker enforces pinning, PruningAnalyzer just looks at scores

### Why This Matters

Ensures pruned context maintains valid structure:
```
<|im_start|>user
[...] <-- low-attention sentences pruned
<|im_end|>
<|im_start|>Qwen
Still readable response structure
<|im_end|>
```

Without pinning, structural markers could fade and be pruned, leaving broken conversation turns.

## Qwen Role (Replacing "Assistant")

**Status**: ✅ IMPLEMENTED - 2025-11-14

**Philosophy**: The model generates from ANY perspective - "assistant" is just one role. We prefer to interact with the AI playing the role of "Qwen" rather than the generic "assistant" persona.

### Implementation

**Backend** (`backend/services/text_generator.py:95`):
- Generation prompt: `<|im_start|>Qwen\n` instead of `<|im_start|>assistant\n`
- Model receives "Qwen" role directly in chat template
- All generated tokens tagged with `message_role="Qwen"`

**Frontend**:
- UI displays "Qwen" in message bubbles and turn headers
- CSS styling: `.message.Qwen`, `.attention-turn.turn-Qwen`
- Consistent throughout token stream and visualization

**Model Compatibility**:
- Model doesn't care about role string - `<|im_start|>Qwen\n` works exactly like `<|im_start|>assistant\n`
- Chat template structure is what matters, not the role label
- Model trained on "assistant" can generate perfectly as "Qwen"

## Settings Persistence (localStorage)

**Status**: ✅ IMPLEMENTED - 2025-11-14

**Goal**: Improve testing workflow by persisting settings across page refreshes. No need to reconfigure settings for each test.

### What Gets Saved

**All user settings** (`frontend/src/components/chat.js:238-246`):
- **Generation**: model name, max length, temperature, top-p
- **Attention**: decay mode, decay rate, aggregation mode, normalize, scaling mode, scaling factor, boost multiplier
- **Distance Weighting**: mode, min distance, scale
- **Other**: system prompt, stream mode

### How It Works

**Auto-save on any change**:
```javascript
// Triggered on slider drag, dropdown change, checkbox toggle, text input
input.addEventListener('input', () => this.saveSettings());
```

**Load on page initialization**:
```javascript
async initialize() {
    this.loadSettings();  // Restore saved settings
    await apiService.connect();
    // ...
}
```

**Storage location**: `localStorage['haloweave_settings']` (browser local storage, persists indefinitely)

### Important: Normalization Default

**Normalization is now OFF by default** (`frontend/public/index.html:150`):
- Normalization makes brightness relative instead of absolute
- Hides true attention accumulation values
- Users should see raw scores [0-1] reflecting actual attention
- Can be enabled if experimenting with relative visualization

## Sentence Brightness API (WORKING)

**Status**: ✅ IMPLEMENTED - 2025-11-15

**Goal**: Expose sentence-level attention aggregation for pruning analysis and manual inspection of what the model finds valuable.

### API Endpoint

**`GET /api/sentence_brightness`** (`backend/routes/chat.py:235-303`)

Returns all sentences in the conversation ordered by max brightness (brightest first).

**Response Format**:
```json
{
  "total_sentences": 42,
  "total_tokens": 387,
  "sentences": [
    {
      "text": "You are Qwen, an AI participating in a research project.",
      "turn_id": 0,
      "sentence_id": 0,
      "message_role": "system",
      "max_brightness": 0.9876543210123456,
      "peak_raw_attention": 0.000123456789,
      "token_count": 12
    },
    ...
  ]
}
```

**Key Fields**:
- `max_brightness`: Peak `attention_score` in sentence (accumulated over time, 0-1 range)
- `peak_raw_attention`: Peak raw attention value from most recent generation step
- `text`: Reconstructed sentence text from tokens
- `turn_id`, `sentence_id`, `message_role`: Grouping metadata for tracking

**Full Precision**: All values reported at full float64 precision (15+ significant digits) - no rounding applied.

### Implementation Details

**Fixed: Attention Score Sync** (`backend/services/text_generator.py:295-320, 657-659`)

Previously, `AttentionTracker` computed updated scores during generation but never synced them back to `ConversationState.tokens`. The API endpoint was reading stale fail-bright 1.0 scores.

**Solution**: Added `ConversationState.update_attention_scores()` method:
- Called after each `tracker.update_attention()` in generation loop
- Syncs `attention_score` and `raw_attention` from tracker to conversation state
- Preserves all other token metadata (turn_id, sentence_id, etc.)

**Full Precision Storage** (`backend/services/attention_tracker.py:296-297`)

Removed 6-decimal rounding to preserve full precision:
```python
attention_score=updated_score,  # Full precision (was: round(..., 6))
raw_attention={"step": step, "value": raw_attention}  # Full precision
```

This enables detecting very small attention values (< 0.000001) for aggressive pruning experiments.

### Usage

1. Start conversation and generate multiple turns
2. Query endpoint: `GET http://localhost:8000/api/sentence_brightness`
3. Inspect brightness values:
   - **Top sentences** (high max_brightness): Model actively referencing
   - **Bottom sentences** (low max_brightness): Candidates for pruning
   - **peak_raw_attention**: Shows if sentence was attended to in last generation step

## Brightness-Based Context Pruning (WORKING)

**Status**: ✅ IMPLEMENTED - 2025-11-15

**Goal**: Extend effective context window by automatically deleting low-attention sentences when token count exceeds threshold.

### The Problem

Every conversation eventually grows too large for the context window. Traditional solutions suck:
- **FIFO/Sliding Window**: Deletes oldest tokens regardless of importance. System prompt and early context often contain critical information.
- **Summarization**: Model rewords everything, losing direct quotes and precise data. Introduces hallucinations and drift.

**What we need**: Delete unimportant information while preserving important context.

### The Solution: Brightness-Based Culling

Harness the attention calculation the model already does on every forward pass. Average attention scores over time to give each token a "brightness" score (0.0-1.0). Delete whole sentences with uniformly low brightness.

**Key principle**: Only prune sentences where ALL tokens are dim (low max brightness). A single bright token keeps the whole sentence alive.

### Architecture: Soft-Delete

**Core design decision**: Don't actually remove tokens from the list. Mark them `deleted=True` and filter them out.

```python
# backend/models/config.py
class TokenAttention:
    token: str
    token_id: int
    position: int              # Birth position, never changes
    attention_score: float     # Accumulated brightness (0.0-1.0)
    deleted: bool = False      # Soft-delete flag
    # ... other metadata
```

**Why soft-delete?**
1. **Position stability**: Token position numbers stay unique forever (no collisions after pruning)
2. **Perfect audit trail**: Full conversation history preserved in the list
3. **Can undelete**: Just flip the flag back to False
4. **Clean filtering**: `active_tokens = [t for t in tokens if not t.deleted]`
5. **Memory cheap**: Tokens are tiny, even 100k tokens = ~10MB

### Implementation

**Backend pruning loop** (`backend/routes/chat.py:145-204`):
```python
# After generation completes, check token count
if max_context_tokens and active_count > max_context_tokens:
    while active_count > max_context_tokens:
        # Find sentence with lowest max brightness
        sentences = analyzer.aggregate_by_sentence(active_tokens)
        dimmest = min(sentences, key=lambda s: s["max_attention"])

        # Mark all tokens in that sentence as deleted
        conversation_state.prune_sentence(turn_id, sentence_id, role)

        # Send pruning event to frontend for animation
        await websocket.send("pruning", {...})
```

**Token filtering throughout pipeline**:
- `ConversationState.get_input_ids()`: Filters deleted tokens before sending to model
- `AttentionTracker.update_attention()`: Only processes active tokens
- Context reconstruction: `[t for t in tokens if not t.deleted]`

**Frontend animation** (`frontend/src/components/chat.js:428-468`):
```javascript
handlePruning(event) {
    const sentenceElement = findSentence(event.turn_id, event.sentence_id);

    // Red flash (0.1s) → fade out (0.3s) → remove from DOM
    sentenceElement.style.backgroundColor = '#ff4444';
    setTimeout(() => sentenceElement.style.opacity = '0', 100);
    setTimeout(() => sentenceElement.remove(), 400);
}
```

### Configuration

**UI Setting**: Max Context Tokens (default: 500)
- `frontend/public/index.html:92-97` - Input field
- `0 = no pruning`
- Recommendation: Start at 500, increase if you hit VRAM limits

**Backend**:
- `max_context_tokens` parameter in `GenerationRequest`
- Pruning runs after each generation completes
- Safety limit: max 100 iterations per generation

### API Endpoints

**`GET /api/sentence_brightness`** - Pruning analysis
```json
{
  "total_sentences": 42,
  "total_tokens": 520,
  "sentences": [
    {
      "text": "You are Qwen, an AI...",
      "turn_id": 0,
      "sentence_id": 0,
      "message_role": "system",
      "max_brightness": 0.9876,
      "peak_raw_attention": 0.000123,
      "token_count": 12,
      "deleted": false,
      "partially_deleted": false
    }
  ]
}
```

**`GET /api/raw_tokens`** - Complete audit trail
```json
{
  "total_tokens": 520,
  "active_tokens": 485,
  "deleted_tokens": 35,
  "tokens": [
    {"token": "Hello", "position": 0, "deleted": false, ...},
    {"token": "faded", "position": 147, "deleted": true, ...}
  ]
}
```

**Export Data button**: Fetches raw token list including deleted tokens for full audit trail.

### How It Works (Example)

1. User sets max context to 500 tokens
2. Generation completes with 520 active tokens
3. Backend finds lowest brightness sentence: `"- 1 tsp salt"` (brightness 0.15)
4. Marks all tokens in that sentence as `deleted=True` (8 tokens)
5. Sends pruning WebSocket event to frontend
6. Frontend: red flash → fade out → remove from DOM (0.4s total)
7. Now at 512 tokens, loop continues
8. Next dimmest: `"- 2 tsp vanilla extract"` (brightness 0.17)
9. Prune it (10 tokens deleted)
10. Now at 502 tokens, loop continues
11. Next dimmest: `"Preheat oven to 350°F"` (brightness 0.23)
12. Prune it (6 tokens deleted)
13. Now at 496 tokens, **under threshold**, pruning stops

**Result**: 24 tokens pruned, 496 remain. Low-value procedural content removed, important context preserved.

### Verified Behavior (2025-11-15)

**Test conversation**: Cookie recipe + discussion about Dexter Michigan

**Pruned sentences** (low brightness):
```
"- 1 tsp salt" (0.370)
"- 2 tsp vanilla extract" (0.371)
```
✅ Correct - ingredient list items not being actively referenced

**Preserved sentences** (high brightness):
```
"You are Qwen, an AI participating in a research project." (0.992)
"How can I assist you with your research..." (0.912)
User questions about Dexter Michigan
Keywords like "Dexter" that were referenced multiple times
```
✅ Correct - system prompt, conversational anchors, and actively referenced content

### Known Limitations

1. **VRAM still an issue**: Pruning extends the conversation, but doesn't reduce VRAM usage during generation. Still limited by model size + context length in VRAM.
2. **No undo**: Once pruned and new tokens generated, can't restore deleted context (soft-delete preserves history, but model never sees it again)
3. **Aggressive pruning may lose context**: If threshold too low, may prune important background information
4. **No [...] insertion yet**: Deleted sentences just disappear. Could insert `[...]` token to mark gaps.

### Future Improvements

- Insert `[...]` replacement token where sentences were pruned
- Preserve last N turns regardless of brightness (protect recent context)
- Pruning statistics UI (tokens saved, context window extension graph)
- Manual pruning controls (click sentence to prune it)
- Pruning presets (aggressive/balanced/conservative)

## Stop Token Defense (WORKING)

**Status**: ✅ FIXED - 2025-11-15

**Problem**: Model can generate `<|im_start|>` token and break out of its role, creating fake user turns:

```
<|im_start|>Qwen
The Welsh domestic alcohol market is...
<|im_start|>user  ← Model generated this!
Sure, could you provide some details...
```

### Solution: Defense in Depth

**Layer 1: Logit Banning** (`backend/services/text_generator.py:588-593`)
```python
if hasattr(self.tokenizer, 'im_start_id'):
    next_token_logits[:, self.tokenizer.im_start_id] = float('-inf')
```
- Prevents `<|im_start|>` from being sampled
- Primary defense, catches 99% of cases

**Layer 2: Stop Token Detection** (`backend/services/text_generator.py:640-645`)
```python
if next_token_text.strip() in ['<|im_start|>', '<|im_end|>', ...]:
    logger.warning(...)  # If <|im_start|> slipped through
    break
```
- Safety net if banning fails
- Stops generation immediately, token discarded
- Logs warning so you know primary defense failed

**Result**: Model cannot generate fake conversation turns. Generation stops cleanly if it tries to break out of its role.

## Future Improvements (Ideas)

- Insert `[...]` replacement token where sentences were pruned
- Optional absolute score display (raw numbers alongside colors)
- Multiple normalization strategies (global vs local)
- Attention pattern analysis (which tokens attended to which)
- Historical attention tracking across sessions
- Manual pruning UI (click sentence to delete it)
- Undo pruning (restore deleted sentences)
- KV cache optimization to reduce VRAM usage
- Quantization support for larger models

---

**Last Updated**: 2025-11-15
**GPU Tested On**: NVIDIA RTX 4090 (24GB VRAM)
**Python Version**: 3.12
**CUDA Version**: 12.8
**Status**:
- ✅ Attention visualization fully functional
- ✅ Token grouping working (tested with real conversations)
- ✅ Distance weighting implemented and tested (filters recency bias)
- ✅ Sentence brightness API working (full precision reporting)
- ✅ Stop token defense preventing fake conversation turns
- ✅ **Brightness-based context pruning implemented and working** (soft-delete architecture)
- ⚠️ VRAM management still challenging (pruning extends conversation, doesn't reduce VRAM usage)
