/**
 * API Service for handling WebSocket and REST communication with the backend
 */

class APIService {
    constructor() {
        this.ws = null;
        this.connected = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;
        this.reconnectDelay = 2000;

        // Backend URL
        this.wsUrl = 'ws://localhost:8000/api/ws/generate';
        this.httpUrl = 'http://localhost:8000/api';

        // Event handlers
        this.onConnect = null;
        this.onDisconnect = null;
        this.onGenerationStep = null;
        this.onGenerationComplete = null;
        this.onError = null;
    }

    /**
     * Connect to WebSocket server
     */
    connect() {
        if (this.connected) {
            console.log('Already connected');
            return Promise.resolve();
        }

        return new Promise((resolve, reject) => {
            console.log('Connecting to WebSocket...');

            try {
                this.ws = new WebSocket(this.wsUrl);

                this.ws.onopen = () => {
                    console.log('WebSocket connected');
                    this.connected = true;
                    this.reconnectAttempts = 0;

                    if (this.onConnect) {
                        this.onConnect();
                    }

                    resolve();
                };

                this.ws.onmessage = (event) => {
                    this.handleMessage(event.data);
                };

                this.ws.onerror = (error) => {
                    console.error('WebSocket error:', error);

                    if (this.onError) {
                        this.onError('Connection error');
                    }

                    reject(error);
                };

                this.ws.onclose = () => {
                    console.log('WebSocket disconnected');
                    this.connected = false;

                    if (this.onDisconnect) {
                        this.onDisconnect();
                    }

                    // Attempt to reconnect
                    if (this.reconnectAttempts < this.maxReconnectAttempts) {
                        this.reconnectAttempts++;
                        console.log(`Reconnecting (attempt ${this.reconnectAttempts})...`);
                        setTimeout(() => this.connect(), this.reconnectDelay);
                    }
                };

            } catch (error) {
                console.error('Failed to create WebSocket:', error);
                reject(error);
            }
        });
    }

    /**
     * Disconnect from WebSocket server
     */
    disconnect() {
        if (this.ws) {
            this.ws.close();
            this.ws = null;
            this.connected = false;
        }
    }

    /**
     * Handle incoming WebSocket messages
     */
    handleMessage(data) {
        try {
            // Debug: log problematic messages
            if (data.length > 200 && data.length < 300) {
                console.log('Message sample around position 248:', data.substring(230, 260));
            }

            const message = JSON.parse(data);

            switch (message.type) {
                case 'step':
                    if (this.onGenerationStep) {
                        this.onGenerationStep(message.data);
                    }
                    break;

                case 'done':
                    if (this.onGenerationComplete) {
                        this.onGenerationComplete();
                    }
                    break;

                case 'pruning':
                    console.log('Pruning event:', message);
                    if (this.onPruning) {
                        this.onPruning(message);
                    }
                    break;

                case 'error':
                    console.error('Server error:', message.error);
                    if (this.onError) {
                        this.onError(message.error);
                    }
                    break;

                default:
                    console.warn('Unknown message type:', message.type);
            }

        } catch (error) {
            console.error('Error parsing message:', error);
        }
    }

    /**
     * Send generation request via WebSocket
     */
    async generateStreaming(messages, generationConfig, attentionConfig, systemPrompt = null, maxContextTokens = null) {
        if (!this.connected) {
            await this.connect();
        }

        const request = {
            messages: messages,
            generation_config: generationConfig,
            attention_config: attentionConfig,
            stream: true,
            system_prompt: systemPrompt,
            max_context_tokens: maxContextTokens
        };

        console.log('Sending generation request:', request);
        this.ws.send(JSON.stringify(request));
    }

    /**
     * Send generation request via HTTP (non-streaming)
     */
    async generateComplete(messages, generationConfig, attentionConfig, systemPrompt = null, maxContextTokens = null) {
        const request = {
            messages: messages,
            generation_config: generationConfig,
            attention_config: attentionConfig,
            stream: false,
            system_prompt: systemPrompt,
            max_context_tokens: maxContextTokens
        };

        try {
            const response = await fetch(`${this.httpUrl}/generate`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(request)
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            return data;

        } catch (error) {
            console.error('HTTP request failed:', error);
            throw error;
        }
    }

    /**
     * Load a model
     */
    async loadModel(modelName) {
        try {
            const response = await fetch(`${this.httpUrl}/load_model?model_name=${encodeURIComponent(modelName)}`, {
                method: 'POST'
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            return data;

        } catch (error) {
            console.error('Failed to load model:', error);
            throw error;
        }
    }

    /**
     * Health check
     */
    async healthCheck() {
        try {
            const response = await fetch(`${this.httpUrl}/health`);

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            return data;

        } catch (error) {
            console.error('Health check failed:', error);
            throw error;
        }
    }

    /**
     * Reset attention tracker
     */
    async resetTracker() {
        try {
            const response = await fetch(`${this.httpUrl}/reset_tracker`, {
                method: 'POST'
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();
            return data;

        } catch (error) {
            console.error('Reset tracker failed:', error);
            throw error;
        }
    }

    /**
     * Restart backend server (to free CUDA memory when switching models)
     */
    async restartServer() {
        try {
            const response = await fetch(`${this.httpUrl}/restart`, {
                method: 'POST'
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const data = await response.json();

            // Disconnect WebSocket since server is restarting
            this.disconnect();

            return data;

        } catch (error) {
            console.error('Restart server failed:', error);
            throw error;
        }
    }
}

// Export singleton instance
export const apiService = new APIService();
