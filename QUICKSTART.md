# Quick Start Guide

Get the Attention Heatmap Visualizer running in 3 steps!

## Option 1: Automated Start (Linux/Mac)

```bash
cd attention_heatmap
./start.sh
```

Then open: `http://localhost:8080/public/index.html`

## Option 2: Manual Start

### Step 1: Start the Backend

```bash
cd attention_heatmap/backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Backend will run on `http://localhost:8000`

### Step 2: Start the Frontend

In a new terminal:

```bash
cd attention_heatmap/frontend
python -m http.server 8080
```

Frontend will run on `http://localhost:8080`

### Step 3: Open in Browser

Navigate to: `http://localhost:8080/public/index.html`

## First Use

1. Wait for "Connected" status (top right)
2. Type a message in the input box
3. Press Send or hit Enter
4. Watch the attention heatmap appear in real-time!

### Try These Examples

**Simple greeting:**
```
Tell me about artificial intelligence
```

**Creative writing:**
```
Write a short poem about the ocean
```

**Code generation:**
```
Write a Python function that calculates fibonacci numbers
```

## Experiment with Settings

### For faster generation:
- Model: `distilgpt2`
- Max Length: `30`

### For more creative output:
- Temperature: `1.2`
- Top-P: `0.95`

### For stronger attention decay:
- Decay Mode: `exponential`
- Decay Rate: `0.3`

## Understanding the Visualization

- **Bright, glowing tokens** = The model is paying high attention to these
- **Faded, dark tokens** = The model is ignoring these
- **Hover over tokens** = See exact attention score
- **Click Replay** = Watch the generation again in slow motion

## Troubleshooting

**Connection failed?**
- Make sure backend is running on port 8000
- Check that you activated the virtual environment

**Slow generation?**
- Try `distilgpt2` (smaller, faster model)
- Reduce max length
- GPU recommended for best performance

**Out of memory?**
- Use `distilgpt2` instead of larger models
- Reduce max length to 30-50 tokens
- Close other applications

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Experiment with different decay and aggregation modes
- Try the replay feature to study attention patterns
- Check out `/docs` endpoint for API documentation

Enjoy exploring attention patterns!
