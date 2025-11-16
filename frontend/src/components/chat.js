/**
 * Main chat interface component
 */

import { apiService } from '../services/api.js';
import { HeatmapVisualizer } from './heatmap.js';

export class ChatInterface {
    constructor() {
        this.messages = [];
        this.isGenerating = false;
        this.heatmap = new HeatmapVisualizer('attentionDisplay');

        // DOM elements
        this.chatMessages = document.getElementById('chatMessages');
        this.userInput = document.getElementById('userInput');
        this.sendButton = document.getElementById('sendButton');
        this.statusIndicator = document.getElementById('connectionStatus');
        this.statusText = document.getElementById('statusText');

        // Settings
        this.settings = {
            generation: this.getGenerationSettings(),
            attention: this.getAttentionSettings(),
            stream: document.getElementById('streamMode').checked
        };

        // Bind event handlers
        this.setupEventListeners();
        this.setupAPIHandlers();
    }

    /**
     * Initialize the interface
     */
    async initialize() {
        console.log('Initializing chat interface...');

        // Load saved settings from localStorage
        this.loadSettings();

        try {
            // Connect to WebSocket
            await apiService.connect();

            // Check health
            const health = await apiService.healthCheck();
            console.log('Server health:', health);

            // Load initial model if not loaded
            if (!health.model_loaded) {
                this.updateStatus('loading', 'Loading model...');
                const modelName = document.getElementById('modelName').value;
                await apiService.loadModel(modelName);
                this.updateStatus('connected', 'Connected');
            }

        } catch (error) {
            console.error('Initialization error:', error);
            this.updateStatus('disconnected', 'Connection failed');
        }
    }

    /**
     * Setup event listeners
     */
    setupEventListeners() {
        // Send button
        this.sendButton.addEventListener('click', () => this.sendMessage());

        // Enter key in textarea (Shift+Enter for new line)
        this.userInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Settings change listeners
        this.setupSettingsListeners();

        // Replay controls
        document.getElementById('replayButton').addEventListener('click', () => {
            const speed = parseFloat(document.getElementById('replaySpeed').value);
            this.heatmap.startReplay(speed);
        });

        document.getElementById('pauseButton').addEventListener('click', () => {
            if (this.heatmap.isReplaying) {
                this.heatmap.pauseReplay();
                document.getElementById('pauseButton').textContent = 'Resume';
            } else {
                this.heatmap.resumeReplay();
                document.getElementById('pauseButton').textContent = 'Pause';
            }
        });

        document.getElementById('replaySpeed').addEventListener('input', (e) => {
            const speed = parseFloat(e.target.value);
            document.getElementById('replaySpeedValue').textContent = speed.toFixed(1) + 'x';
            this.heatmap.setReplaySpeed(speed);
        });

        // Export button
        document.getElementById('exportButton').addEventListener('click', () => {
            this.exportData();
        });

        // Clear button
        document.getElementById('clearButton').addEventListener('click', () => {
            this.clearChat();
        });
    }

    /**
     * Setup settings listeners
     */
    setupSettingsListeners() {
        // Range inputs with value display
        const rangeInputs = [
            { id: 'maxLength', valueId: 'maxLengthValue' },
            { id: 'temperature', valueId: 'temperatureValue', decimals: 1 },
            { id: 'topP', valueId: 'topPValue', decimals: 1 },
            // decayRate is now a number input, not a range slider
            { id: 'scalingFactor', valueId: 'scalingFactorValue', decimals: 1 },
            { id: 'boostMultiplier', valueId: 'boostMultiplierValue', decimals: 1 },
            { id: 'minDistance', valueId: 'minDistanceValue' },
            { id: 'distanceScale', valueId: 'distanceScaleValue', decimals: 1 },
        ];

        rangeInputs.forEach(({ id, valueId, decimals = 0 }) => {
            const input = document.getElementById(id);
            const valueDisplay = document.getElementById(valueId);

            input.addEventListener('input', (e) => {
                const value = parseFloat(e.target.value);
                valueDisplay.textContent = decimals > 0 ? value.toFixed(decimals) : value;
                this.saveSettings();
            });
        });

        // Save settings for all other inputs (selects, checkboxes, text inputs)
        const settingInputs = [
            'modelName', 'decayMode', 'decayRate', 'aggregationMode', 'normalize',
            'scalingMode', 'distanceWeightMode', 'systemPrompt', 'streamMode'
        ];
        settingInputs.forEach(id => {
            const input = document.getElementById(id);
            if (input) {
                const eventType = input.type === 'checkbox' ? 'change' : 'input';
                input.addEventListener(eventType, () => this.saveSettings());
            }
        });

        // Model change - restart backend to avoid CUDA OOM
        document.getElementById('modelName').addEventListener('change', async (e) => {
            if (!this.isGenerating) {
                try {
                    this.updateStatus('loading', 'Restarting backend...');

                    // Restart backend to free CUDA memory
                    await apiService.restartServer();

                    // Wait for backend to come back online
                    let retries = 0;
                    const maxRetries = 10;
                    while (retries < maxRetries) {
                        await new Promise(resolve => setTimeout(resolve, 1000));
                        try {
                            await apiService.healthCheck();
                            // Reconnect WebSocket
                            await apiService.connect();
                            this.updateStatus('connected', 'Connected');
                            console.log('Backend restarted successfully');
                            return;
                        } catch (err) {
                            retries++;
                            console.log(`Waiting for backend... (${retries}/${maxRetries})`);
                        }
                    }

                    throw new Error('Backend restart timed out');

                } catch (error) {
                    console.error('Failed to restart backend:', error);
                    this.updateStatus('error', 'Restart failed');
                }
            }
        });
    }

    /**
     * Setup API event handlers
     */
    setupAPIHandlers() {
        apiService.onConnect = () => {
            this.updateStatus('connected', 'Connected');
        };

        apiService.onDisconnect = () => {
            this.updateStatus('disconnected', 'Disconnected');
        };

        apiService.onGenerationStep = (step) => {
            this.handleGenerationStep(step);
        };

        apiService.onGenerationComplete = () => {
            this.handleGenerationComplete();
        };

        apiService.onPruning = (pruningEvent) => {
            this.handlePruning(pruningEvent);
        };

        apiService.onError = (error) => {
            this.showError(error);
        };
    }

    /**
     * Get current generation settings
     */
    getGenerationSettings() {
        return {
            model_name: document.getElementById('modelName').value,
            max_length: parseInt(document.getElementById('maxLength').value),
            temperature: parseFloat(document.getElementById('temperature').value),
            top_p: parseFloat(document.getElementById('topP').value),
            top_k: 50,
            do_sample: true
        };
    }

    /**
     * Get current attention settings
     */
    getAttentionSettings() {
        return {
            decay_mode: document.getElementById('decayMode').value,
            decay_rate: parseFloat(document.getElementById('decayRate').value),
            aggregation_mode: document.getElementById('aggregationMode').value,
            normalize: document.getElementById('normalize').checked,
            scaling_mode: document.getElementById('scalingMode').value,
            scaling_factor: parseFloat(document.getElementById('scalingFactor').value),
            boost_multiplier: parseFloat(document.getElementById('boostMultiplier').value),
            distance_weight_mode: document.getElementById('distanceWeightMode').value,
            min_distance: parseInt(document.getElementById('minDistance').value),
            distance_scale: parseFloat(document.getElementById('distanceScale').value)
        };
    }

    /**
     * Save settings to localStorage
     */
    saveSettings() {
        const settings = {
            generation: this.getGenerationSettings(),
            attention: this.getAttentionSettings(),
            system_prompt: document.getElementById('systemPrompt').value,
            stream: document.getElementById('streamMode').checked,
            max_context_tokens: parseInt(document.getElementById('maxContextTokens').value) || 500
        };
        localStorage.setItem('haloweave_settings', JSON.stringify(settings));
        console.log('Settings saved to localStorage');
    }

    /**
     * Load settings from localStorage
     */
    loadSettings() {
        try {
            const saved = localStorage.getItem('haloweave_settings');
            if (!saved) return;

            const settings = JSON.parse(saved);
            console.log('Loading saved settings:', settings);

            // Generation settings
            if (settings.generation) {
                if (settings.generation.model_name) document.getElementById('modelName').value = settings.generation.model_name;
                if (settings.generation.max_length) document.getElementById('maxLength').value = settings.generation.max_length;
                if (settings.generation.temperature) document.getElementById('temperature').value = settings.generation.temperature;
                if (settings.generation.top_p) document.getElementById('topP').value = settings.generation.top_p;
            }

            // Attention settings
            if (settings.attention) {
                if (settings.attention.decay_mode) document.getElementById('decayMode').value = settings.attention.decay_mode;
                if (settings.attention.decay_rate !== undefined) document.getElementById('decayRate').value = settings.attention.decay_rate;
                if (settings.attention.aggregation_mode) document.getElementById('aggregationMode').value = settings.attention.aggregation_mode;
                if (settings.attention.normalize !== undefined) document.getElementById('normalize').checked = settings.attention.normalize;
                if (settings.attention.scaling_mode) document.getElementById('scalingMode').value = settings.attention.scaling_mode;
                if (settings.attention.scaling_factor) document.getElementById('scalingFactor').value = settings.attention.scaling_factor;
                if (settings.attention.boost_multiplier) document.getElementById('boostMultiplier').value = settings.attention.boost_multiplier;
                if (settings.attention.distance_weight_mode) document.getElementById('distanceWeightMode').value = settings.attention.distance_weight_mode;
                if (settings.attention.min_distance !== undefined) document.getElementById('minDistance').value = settings.attention.min_distance;
                if (settings.attention.distance_scale) document.getElementById('distanceScale').value = settings.attention.distance_scale;
            }

            // Other settings
            if (settings.system_prompt) document.getElementById('systemPrompt').value = settings.system_prompt;
            if (settings.stream !== undefined) document.getElementById('streamMode').checked = settings.stream;
            if (settings.max_context_tokens !== undefined) document.getElementById('maxContextTokens').value = settings.max_context_tokens;

            // Update value displays for range inputs
            document.getElementById('maxLengthValue').textContent = document.getElementById('maxLength').value;
            document.getElementById('temperatureValue').textContent = parseFloat(document.getElementById('temperature').value).toFixed(1);
            document.getElementById('topPValue').textContent = parseFloat(document.getElementById('topP').value).toFixed(1);
            document.getElementById('scalingFactorValue').textContent = parseFloat(document.getElementById('scalingFactor').value).toFixed(1);
            document.getElementById('boostMultiplierValue').textContent = parseFloat(document.getElementById('boostMultiplier').value).toFixed(1);
            document.getElementById('minDistanceValue').textContent = document.getElementById('minDistance').value;
            document.getElementById('distanceScaleValue').textContent = parseFloat(document.getElementById('distanceScale').value).toFixed(1);

        } catch (error) {
            console.error('Failed to load settings from localStorage:', error);
        }
    }

    /**
     * Send a message
     */
    async sendMessage() {
        const content = this.userInput.value.trim();

        if (!content || this.isGenerating) {
            return;
        }

        // Add user message
        this.addMessage('user', content);
        this.userInput.value = '';

        // Update settings
        this.settings.generation = this.getGenerationSettings();
        this.settings.attention = this.getAttentionSettings();
        this.settings.stream = document.getElementById('streamMode').checked;

        // Start generation
        this.isGenerating = true;
        this.sendButton.disabled = true;
        this.updateStatus('generating', 'Generating...');

        // Clear previous attention display
        this.heatmap.clear();

        // Show replay controls
        document.getElementById('replayControls').style.display = 'block';

        // Get system prompt and max context tokens
        const systemPrompt = document.getElementById('systemPrompt').value.trim();
        const maxContextTokens = parseInt(document.getElementById('maxContextTokens').value) || null;

        try {
            if (this.settings.stream) {
                // Streaming mode
                await apiService.generateStreaming(
                    this.messages,
                    this.settings.generation,
                    this.settings.attention,
                    systemPrompt,
                    maxContextTokens
                );
            } else {
                // Non-streaming mode
                const response = await apiService.generateComplete(
                    this.messages,
                    this.settings.generation,
                    this.settings.attention,
                    systemPrompt,
                    maxContextTokens
                );

                // Add Qwen message
                this.addMessage('Qwen', response.message.content);

                // Display all tokens
                this.heatmap.updateTokens(response.tokens);

                // Store generation steps for replay
                if (response.generation_steps) {
                    response.generation_steps.forEach(step => {
                        this.heatmap.addGenerationStep(step);
                    });
                }

                this.handleGenerationComplete();
            }

        } catch (error) {
            console.error('Generation error:', error);
            this.showError('Generation failed: ' + error.message);
            this.isGenerating = false;
            this.sendButton.disabled = false;
            this.updateStatus('connected', 'Connected');
        }
    }

    /**
     * Handle a generation step from streaming
     */
    handleGenerationStep(step) {
        console.log('Generation step:', step);

        // Add to heatmap
        this.heatmap.addGenerationStep(step);
    }

    /**
     * Handle generation completion
     */
    handleGenerationComplete() {
        console.log('Generation complete');

        // Build complete message from tokens
        const tokens = this.heatmap.tokens;
        if (tokens.length > 0) {
            const content = tokens.map(t => t.token).join('');
            this.addMessage('Qwen', content);
        }

        this.isGenerating = false;
        this.sendButton.disabled = false;
        this.updateStatus('connected', 'Connected');
    }

    /**
     * Handle sentence pruning event from server
     */
    handlePruning(event) {
        console.log('Pruning sentence:', event);

        // Find the sentence element in the heatmap
        const turnSelector = `.attention-turn[data-turn="${event.turn_id}"]`;
        const sentenceSelector = `.attention-sentence[data-sentence="${event.sentence_id}"]`;
        const turnElement = this.heatmap.container.querySelector(turnSelector);

        if (!turnElement) {
            console.warn(`Turn ${event.turn_id} not found for pruning`);
            return;
        }

        const sentenceElement = turnElement.querySelector(sentenceSelector);
        if (!sentenceElement) {
            console.warn(`Sentence ${event.sentence_id} in turn ${event.turn_id} not found for pruning`);
            return;
        }

        // Apply pruning animation: red flash → fade out → remove
        sentenceElement.style.transition = 'background-color 0.1s ease, opacity 0.3s ease 0.1s';
        sentenceElement.style.backgroundColor = '#ff4444';  // Red flash

        // After 100ms, start fade out
        setTimeout(() => {
            sentenceElement.style.opacity = '0';
        }, 100);

        // After animation completes (400ms total), remove element
        setTimeout(() => {
            sentenceElement.remove();

            // If turn is now empty, remove it too
            const remainingSentences = turnElement.querySelectorAll('.attention-sentence');
            if (remainingSentences.length === 0) {
                turnElement.remove();
            }
        }, 400);

        console.log(`Pruned: ${event.tokens_deleted} tokens (brightness: ${event.max_brightness.toFixed(3)})`);
    }

    /**
     * Add a message to the chat
     */
    addMessage(role, content) {
        const message = { role, content };
        this.messages.push(message);

        // Remove welcome message if present
        const welcomeMsg = this.chatMessages.querySelector('.welcome-message');
        if (welcomeMsg) {
            welcomeMsg.remove();
        }

        // Create message element
        const messageEl = document.createElement('div');
        messageEl.className = `message ${role}`;

        const roleEl = document.createElement('div');
        roleEl.className = 'message-role';
        // Display model name for Qwen role, capitalize others
        if (role === 'Qwen') {
            const modelName = this.settings.generation?.model_name || 'Qwen';
            // Extract just the model name (e.g., "Qwen2.5-7B-Instruct" -> "Qwen")
            roleEl.textContent = modelName.split(/[\/\-\.]/)[0];
        } else {
            roleEl.textContent = role.charAt(0).toUpperCase() + role.slice(1);
        }

        const contentEl = document.createElement('div');
        contentEl.className = 'message-content';
        contentEl.textContent = content;

        messageEl.appendChild(roleEl);
        messageEl.appendChild(contentEl);

        this.chatMessages.appendChild(messageEl);

        // Auto-scroll
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }

    /**
     * Clear the chat
     */
    async clearChat() {
        this.messages = [];
        this.chatMessages.innerHTML = `
            <div class="welcome-message">
                <h2>Welcome to Attention Heatmap</h2>
                <p>Track how language models pay attention to tokens in real-time.</p>
                <p>Bright tokens = high attention, faded tokens = low attention</p>
            </div>
        `;
        this.heatmap.clear();
        document.getElementById('replayControls').style.display = 'none';

        // Reset the backend attention tracker
        try {
            await apiService.resetTracker();
        } catch (error) {
            console.error('Failed to reset tracker:', error);
        }
    }

    /**
     * Show error message
     */
    showError(message) {
        const errorEl = document.createElement('div');
        errorEl.className = 'message error';
        errorEl.textContent = `Error: ${message}`;
        this.chatMessages.appendChild(errorEl);

        // Don't auto-remove errors - let them stay visible
        // User can clear them manually with Clear Chat button

        // Reset generation state when error occurs
        this.isGenerating = false;
        this.sendButton.disabled = false;
        this.updateStatus('connected', 'Connected');
    }

    /**
     * Update connection status
     */
    updateStatus(status, text) {
        this.statusIndicator.className = 'status-indicator';
        if (status === 'connected') {
            this.statusIndicator.classList.add('connected');
        }
        this.statusText.textContent = text;
    }

    /**
     * Export all data as JSON
     */
    async exportData() {
        try {
            // Fetch raw token data from backend (includes deleted tokens)
            const response = await fetch('http://localhost:8000/api/raw_tokens');
            if (!response.ok) {
                throw new Error('Failed to fetch raw token data');
            }
            const rawTokenData = await response.json();

            const exportData = {
                metadata: {
                    timestamp: new Date().toISOString(),
                    version: "1.0",
                    description: "Attention Heatmap Export - Full conversation with attention tracking (includes deleted tokens)"
                },
                settings: {
                    generation: this.getGenerationSettings(),
                    attention: this.getAttentionSettings(),
                    system_prompt: document.getElementById('systemPrompt').value.trim(),
                    max_context_tokens: parseInt(document.getElementById('maxContextTokens').value) || null
                },
                conversation: {
                    messages: this.messages,
                    total_tokens: rawTokenData.total_tokens,
                    active_tokens: rawTokenData.active_tokens,
                    deleted_tokens: rawTokenData.deleted_tokens
                },
                tokens: rawTokenData.tokens,  // RAW list including deleted tokens
                // NOTE: generation_steps excluded - they contain full context at each step
                // causing exponential size growth. Use tokens array for analysis.
                statistics: this.calculateStatistics()
            };

            // Create a blob and download
            const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `attention_data_${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);

            console.log('Exported data:', exportData);
            console.log(`File size: ~${(blob.size / 1024).toFixed(1)} KB`);
            console.log(`Tokens: ${rawTokenData.total_tokens} total, ${rawTokenData.active_tokens} active, ${rawTokenData.deleted_tokens} deleted`);
        } catch (error) {
            console.error('Export failed:', error);
            alert('Failed to export data. Check console for details.');
        }
    }

    /**
     * Calculate statistics for export
     */
    calculateStatistics() {
        const tokens = this.heatmap.tokens;
        if (tokens.length === 0) {
            return null;
        }

        const scores = tokens.map(t => t.attention_score);
        const sorted = [...scores].sort((a, b) => a - b);

        return {
            total_tokens: tokens.length,
            attention_stats: {
                min: Math.min(...scores),
                max: Math.max(...scores),
                mean: scores.reduce((a, b) => a + b, 0) / scores.length,
                median: sorted[Math.floor(sorted.length / 2)],
                p25: sorted[Math.floor(sorted.length * 0.25)],
                p75: sorted[Math.floor(sorted.length * 0.75)],
                p95: sorted[Math.floor(sorted.length * 0.95)]
            },
            turn_distribution: this.getTurnDistribution(tokens),
            sentence_count: new Set(tokens.map(t => `${t.turn_id}-${t.sentence_id}`)).size
        };
    }

    /**
     * Get token distribution across turns
     */
    getTurnDistribution(tokens) {
        const distribution = {};
        for (const token of tokens) {
            const turnId = token.turn_id || 0;
            if (!distribution[turnId]) {
                distribution[turnId] = {
                    count: 0,
                    role: token.message_role || 'unknown',
                    avg_attention: 0,
                    max_attention: 0
                };
            }
            distribution[turnId].count++;
            distribution[turnId].avg_attention += token.attention_score;
            distribution[turnId].max_attention = Math.max(distribution[turnId].max_attention, token.attention_score);
        }

        // Calculate averages
        for (const turnId in distribution) {
            distribution[turnId].avg_attention /= distribution[turnId].count;
        }

        return distribution;
    }
}
