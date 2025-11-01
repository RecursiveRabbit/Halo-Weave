# Attention Heatmap Visualizer

A real-time visualization tool for tracking and visualizing attention patterns in language models during text generation. Watch tokens glow and fade based on how much attention the model pays to them.

![Attention Heatmap Demo](docs/demo.png)

## Features

- **Real-time Streaming**: Watch attention patterns emerge as the model generates text token-by-token
- **Visual Heatmap**: Tokens glow brightly when receiving high attention, fade when ignored
- **Multiple Decay Algorithms**: Test different temporal decay strategies (exponential, linear, recency-weighted)
- **Attention Aggregation**: Combine attention across layers and heads using various strategies
- **Replay Functionality**: Replay generation sessions at variable speeds to study attention patterns
- **Configurable Generation**: Control temperature, top-p, top-k, and other sampling parameters
- **WebSocket Streaming**: Low-latency real-time updates via WebSocket
- **REST API**: Non-streaming mode for batch analysis

## Architecture

### Backend (Python + FastAPI)
- **FastAPI** server with WebSocket and REST endpoints
- **HuggingFace Transformers** for model loading and generation
- **Attention Tracking System** with temporal decay algorithms
- **Token-level attention extraction** from all layers and heads

### Frontend (Web)
- **Vanilla JavaScript** for maximum performance
- **WebSocket client** for real-time streaming
- **Dynamic CSS-based heatmap** visualization
- **Replay controls** for studying generation history

## Installation

### Prerequisites

- Python 3.8+
- pip
- Modern web browser (Chrome, Firefox, Safari, Edge)
- CUDA-compatible GPU (optional but recommended)

### Backend Setup

1. Navigate to the backend directory:
```bash
cd attention_heatmap/backend
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate  # On Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Frontend Setup

The frontend is pure HTML/CSS/JavaScript and requires no build step. Just serve it with any web server.

## Usage

### Starting the Backend

1. Activate your virtual environment:
```bash
cd attention_heatmap/backend
source venv/bin/activate
```

2. Start the FastAPI server:
```bash
python main.py
```

The server will start on `http://localhost:8000`

You can view the API documentation at `http://localhost:8000/docs`

### Starting the Frontend

1. Serve the frontend directory with any web server. For example, using Python's built-in server:

```bash
cd attention_heatmap/frontend
python -m http.server 8080
```

2. Open your browser to `http://localhost:8080/public/index.html`

3. Wait for the connection status to show "Connected"

4. Start chatting and watch the attention heatmap!

## Configuration

### Generation Settings

- **Model**: Choose from GPT-2 variants (distilgpt2, gpt2, gpt2-medium, gpt2-large)
- **Max Length**: Maximum tokens to generate (10-200)
- **Temperature**: Sampling temperature (0.1-2.0) - higher = more random
- **Top-P**: Nucleus sampling threshold (0.0-1.0)

### Attention Settings

#### Decay Mode
Controls how attention scores decay over time:

- **None**: Simple averaging, no decay
- **Exponential**: `score * exp(-rate * time)` - smooth exponential decay
- **Linear**: `score * max(0, 1 - rate * time)` - linear decay to zero
- **Recency Weighted**: More weight to recent tokens via moving average

#### Aggregation Mode
How to combine attention across layers and heads:

- **Mean**: Average all layers and heads equally
- **Max**: Take maximum attention value
- **Last Layer**: Only use attention from the final layer
- **Weighted Layers**: Weight later layers more heavily

#### Other Settings
- **Decay Rate**: Controls speed of decay (0.0-1.0)
- **Normalize**: Normalize scores to [0, 1] range for consistent visualization
- **Real-time Streaming**: Enable/disable WebSocket streaming

### Replay Controls

After a generation is complete:

- **Replay**: Replay the generation from the beginning
- **Pause/Resume**: Pause and resume replay
- **Speed**: Control replay speed (0.1x - 3.0x)

## How It Works

### Attention Extraction

1. During generation, the model outputs attention tensors for each layer and head
2. For each new token, we extract attention weights from that token to all previous tokens
3. Attention shape: `(num_layers, num_heads, seq_len)`

### Attention Aggregation

Multiple strategies combine attention across layers and heads:

```python
# Mean aggregation
aggregated = attention.mean(dim=(0, 1))  # -> (seq_len,)

# Weighted layers (later layers weighted more)
weights = torch.linspace(0.5, 1.5, num_layers)
weighted = (attention.mean(dim=1).T * weights).T
aggregated = weighted.sum(dim=0)
```

### Temporal Decay

Attention scores decay over time to emphasize recent attention:

```python
# Exponential decay
decayed_score = score * np.exp(-decay_rate * time_elapsed)

# Linear decay
decayed_score = score * max(0, 1 - decay_rate * time_elapsed)
```

### Visualization Mapping

Attention scores (0.0-1.0) map to 10 discrete visualization levels:

- **Level 0-2**: Dark, low attention
- **Level 3-5**: Medium brightness
- **Level 6-9**: Bright with glow effects

High-attention tokens get brighter colors and stronger text shadows.

## API Reference

### WebSocket Endpoint

**`ws://localhost:8000/api/ws/generate`**

Send:
```json
{
    "messages": [
        {"role": "user", "content": "Hello"}
    ],
    "generation_config": {
        "model_name": "gpt2",
        "max_length": 50,
        "temperature": 0.8,
        "top_p": 0.9
    },
    "attention_config": {
        "decay_mode": "exponential",
        "decay_rate": 0.1,
        "aggregation_mode": "mean",
        "normalize": true
    }
}
```

Receive (per token):
```json
{
    "type": "step",
    "data": {
        "step": 0,
        "new_token": {
            "token": " Hello",
            "token_id": 8615,
            "position": 5,
            "attention_score": 0.85
        },
        "context_attentions": [
            {
                "token": "User",
                "token_id": 12982,
                "position": 0,
                "attention_score": 0.32
            }
        ]
    }
}
```

### REST Endpoints

**`POST /api/generate`**

Non-streaming generation. Returns complete response with all tokens and generation steps for replay.

**`POST /api/load_model?model_name=gpt2`**

Pre-load a model to avoid first-request delay.

**`GET /api/health`**

Health check and server status.

## Project Structure

```
attention_heatmap/
├── backend/
│   ├── main.py                      # FastAPI app entry point
│   ├── requirements.txt             # Python dependencies
│   ├── models/
│   │   └── config.py               # Pydantic models & config
│   ├── services/
│   │   ├── attention_tracker.py    # Attention extraction & aggregation
│   │   └── text_generator.py      # Model loading & generation
│   └── routes/
│       └── chat.py                 # API endpoints
├── frontend/
│   ├── public/
│   │   └── index.html              # Main HTML page
│   └── src/
│       ├── components/
│       │   ├── chat.js             # Chat interface logic
│       │   └── heatmap.js          # Token visualization
│       ├── services/
│       │   └── api.js              # WebSocket & HTTP client
│       └── styles/
│           └── main.css            # Styling & heatmap visuals
└── README.md
```

## Extending the Project

### Adding New Decay Algorithms

Edit `backend/services/attention_tracker.py`:

```python
elif mode == DecayMode.CUSTOM:
    # Your custom decay logic
    return score * your_decay_function(time_delta)
```

Add to `models/config.py`:
```python
class DecayMode(str, Enum):
    CUSTOM = "custom"
```

### Adding New Aggregation Modes

Edit `backend/services/attention_tracker.py`:

```python
elif mode == AggregationMode.CUSTOM:
    # Your custom aggregation
    return custom_aggregate(attention)
```

### Custom Visualization Styles

Edit `frontend/src/styles/main.css`:

```css
.attention-token[data-attention="9"] {
    color: #your-color;
    text-shadow: 0 0 20px your-glow-color;
}
```

## Troubleshooting

### Backend won't start

- Check Python version: `python --version` (need 3.8+)
- Ensure virtual environment is activated
- Try installing dependencies again: `pip install -r requirements.txt`

### WebSocket connection fails

- Ensure backend is running on port 8000
- Check CORS settings in `backend/main.py`
- Look for firewall blocking localhost:8000

### Slow generation

- Use smaller model (distilgpt2 instead of gpt2-large)
- Reduce max_length
- If no GPU, generation will be slower - consider using CUDA if available

### Memory issues

- Use smaller models
- Reduce max_length
- Close other applications

## Performance

Typical performance on RTX 4090:
- **GPT-2**: ~50 tokens/second
- **GPT-2 Medium**: ~35 tokens/second
- **GPT-2 Large**: ~20 tokens/second

CPU-only performance will be significantly slower (~2-5 tokens/second).

## Future Enhancements

- [ ] Support for more model architectures (Llama, Mistral, etc.)
- [ ] Attention head visualization (see individual heads)
- [ ] Layer-by-layer attention inspection
- [ ] Attention pattern export (CSV, JSON)
- [ ] Comparative visualization (multiple generations side-by-side)
- [ ] Attention flow diagrams
- [ ] Token-to-token attention graphs
- [ ] Integration with external APIs (OpenAI, Anthropic) where possible

## Contributing

Contributions welcome! This is a research and educational tool for understanding attention mechanisms.

## License

MIT License - feel free to use for research, education, or commercial purposes.

## Acknowledgments

Built with:
- [FastAPI](https://fastapi.tiangolo.com/) - High-performance Python web framework
- [HuggingFace Transformers](https://huggingface.co/transformers/) - State-of-the-art NLP models
- [PyTorch](https://pytorch.org/) - Deep learning framework
