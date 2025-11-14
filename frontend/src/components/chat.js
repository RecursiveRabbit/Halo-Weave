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
            });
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

        // Get system prompt
        const systemPrompt = document.getElementById('systemPrompt').value.trim();

        try {
            if (this.settings.stream) {
                // Streaming mode
                await apiService.generateStreaming(
                    this.messages,
                    this.settings.generation,
                    this.settings.attention,
                    systemPrompt
                );
            } else {
                // Non-streaming mode
                const response = await apiService.generateComplete(
                    this.messages,
                    this.settings.generation,
                    this.settings.attention,
                    systemPrompt
                );

                // Add assistant message
                this.addMessage('assistant', response.message.content);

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
            this.addMessage('assistant', content);
        }

        this.isGenerating = false;
        this.sendButton.disabled = false;
        this.updateStatus('connected', 'Connected');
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
        // Display model name for assistant role, capitalize others
        if (role === 'assistant') {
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
    exportData() {
        const exportData = {
            metadata: {
                timestamp: new Date().toISOString(),
                version: "1.0",
                description: "Attention Heatmap Export - Full conversation with attention tracking"
            },
            settings: {
                generation: this.getGenerationSettings(),
                attention: this.getAttentionSettings(),
                system_prompt: document.getElementById('systemPrompt').value.trim()
            },
            conversation: {
                messages: this.messages,
                token_count: this.heatmap.tokens.length
            },
            tokens: this.heatmap.tokens,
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
