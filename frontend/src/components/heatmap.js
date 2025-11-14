/**
 * Heatmap component for visualizing token attention
 */

export class HeatmapVisualizer {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.tokens = [];
        this.generationSteps = [];
        this.isReplaying = false;
        this.replayIndex = 0;
        this.replaySpeed = 1.0;
        this.replayInterval = null;
    }

    /**
     * Clear the visualization
     */
    clear() {
        this.container.innerHTML = '';
        this.tokens = [];
        this.generationSteps = [];
        this.stopReplay();
    }

    /**
     * Update visualization with new token attention data
     */
    updateTokens(tokenAttentions) {
        this.tokens = tokenAttentions;
        this.render();
    }

    /**
     * Add a generation step for replay
     */
    addGenerationStep(step) {
        this.generationSteps.push(step);

        // Update visualization with latest context
        if (step.context_attentions && step.context_attentions.length > 0) {
            // Add the new token
            const allTokens = [...step.context_attentions, step.new_token];
            this.updateTokens(allTokens);
        }
    }

    /**
     * Group tokens by turn and sentence for structured display
     */
    groupTokens(tokens) {
        const grouped = {};

        for (const token of tokens) {
            const turnId = token.turn_id || 0;
            const sentenceId = token.sentence_id || 0;
            const role = token.message_role || 'user';

            if (!grouped[turnId]) {
                grouped[turnId] = { role, sentences: {} };
            }
            if (!grouped[turnId].sentences[sentenceId]) {
                grouped[turnId].sentences[sentenceId] = [];
            }

            grouped[turnId].sentences[sentenceId].push(token);
        }

        return grouped;
    }

    /**
     * Render tokens with attention heatmap
     */
    render() {
        // Clear container
        this.container.innerHTML = '';

        if (this.tokens.length === 0) {
            this.container.innerHTML = '<div class="welcome-message"><p>Tokens will appear here as they are generated...</p></div>';
            return;
        }

        // Group tokens by turn and sentence
        const grouped = this.groupTokens(this.tokens);
        const fragment = document.createDocumentFragment();

        // Render each turn
        for (const turnId of Object.keys(grouped).sort((a, b) => Number(a) - Number(b))) {
            const turnData = grouped[turnId];
            const turnDiv = document.createElement('div');
            turnDiv.className = `attention-turn turn-${turnData.role}`;
            turnDiv.setAttribute('data-turn', turnId);

            // Add turn header
            const turnHeader = document.createElement('div');
            turnHeader.className = 'turn-header';
            turnHeader.textContent = `Turn ${turnId} - ${turnData.role}`;
            turnDiv.appendChild(turnHeader);

            // Render each sentence within the turn
            for (const sentenceId of Object.keys(turnData.sentences).sort((a, b) => Number(a) - Number(b))) {
                const sentenceTokens = turnData.sentences[sentenceId];
                const sentenceDiv = document.createElement('div');
                sentenceDiv.className = 'attention-sentence';
                sentenceDiv.setAttribute('data-sentence', sentenceId);

                // Calculate peak brightness for this sentence (MAX attention)
                const maxAttention = Math.max(...sentenceTokens.map(t => t.attention_score));
                const avgAttention = sentenceTokens.reduce((sum, t) => sum + t.attention_score, 0) / sentenceTokens.length;

                // Add tooltip data (using data-tooltip for CSS ::before display)
                const tooltipText = `Sentence ${sentenceId} • Peak: ${maxAttention.toFixed(3)} • Avg: ${avgAttention.toFixed(3)} • ${sentenceTokens.length} tokens`;
                sentenceDiv.setAttribute('data-tooltip', tooltipText);
                sentenceDiv.setAttribute('data-max-attention', maxAttention.toFixed(3));

                // Add all tokens in this sentence
                for (const token of sentenceTokens) {
                    const tokenElement = this.createTokenElement(token);
                    sentenceDiv.appendChild(tokenElement);
                }

                turnDiv.appendChild(sentenceDiv);
            }

            fragment.appendChild(turnDiv);
        }

        this.container.appendChild(fragment);

        // Auto-scroll to bottom
        this.container.scrollTop = this.container.scrollHeight;
    }

    /**
     * Create a token element with attention styling
     */
    createTokenElement(tokenData) {
        const span = document.createElement('span');
        span.className = 'attention-token';
        span.textContent = tokenData.token;

        // Map attention score (0-1) to discrete levels (0-9)
        const attentionLevel = this.getAttentionLevel(tokenData.attention_score);
        span.setAttribute('data-attention', attentionLevel);
        span.setAttribute('data-score', tokenData.attention_score.toFixed(3));
        span.setAttribute('data-position', tokenData.position);

        // Add click handler for detailed info
        span.addEventListener('click', () => {
            this.showTokenDetails(tokenData);
        });

        return span;
    }

    /**
     * Map continuous attention score to discrete visualization level
     */
    getAttentionLevel(score) {
        // Map [0, 1] to [0, 9]
        const level = Math.floor(score * 10);
        return Math.min(level, 9);
    }

    /**
     * Show detailed information about a token
     */
    showTokenDetails(tokenData) {
        console.log('Token details:', {
            token: tokenData.token,
            token_id: tokenData.token_id,
            position: tokenData.position,
            attention_score: tokenData.attention_score
        });

        // Could add a modal or tooltip here for richer info
    }

    /**
     * Start replay of generation steps
     */
    startReplay(speed = 1.0) {
        if (this.generationSteps.length === 0) {
            console.warn('No generation steps to replay');
            return;
        }

        this.stopReplay();
        this.replaySpeed = speed;
        this.replayIndex = 0;
        this.isReplaying = true;

        // Clear current display
        this.container.innerHTML = '';
        this.tokens = [];

        // Start replay loop
        const delay = 100 / speed; // Base delay 100ms, adjusted by speed

        this.replayInterval = setInterval(() => {
            if (this.replayIndex >= this.generationSteps.length) {
                this.stopReplay();
                return;
            }

            const step = this.generationSteps[this.replayIndex];

            // Add new token
            if (step.context_attentions && step.context_attentions.length > 0) {
                const allTokens = [...step.context_attentions, step.new_token];
                this.updateTokens(allTokens);
            }

            this.replayIndex++;
        }, delay);
    }

    /**
     * Pause replay
     */
    pauseReplay() {
        if (this.replayInterval) {
            clearInterval(this.replayInterval);
            this.replayInterval = null;
        }
        this.isReplaying = false;
    }

    /**
     * Stop replay and reset
     */
    stopReplay() {
        this.pauseReplay();
        this.replayIndex = 0;
    }

    /**
     * Resume replay from current position
     */
    resumeReplay() {
        if (!this.isReplaying && this.replayIndex < this.generationSteps.length) {
            this.startReplay(this.replaySpeed);
        }
    }

    /**
     * Update replay speed
     */
    setReplaySpeed(speed) {
        this.replaySpeed = speed;
        if (this.isReplaying) {
            // Restart replay with new speed
            const currentIndex = this.replayIndex;
            this.stopReplay();
            this.replayIndex = currentIndex;
            this.startReplay(speed);
        }
    }

    /**
     * Highlight tokens matching a pattern (for future features)
     */
    highlightTokens(pattern) {
        const tokenElements = this.container.querySelectorAll('.attention-token');

        tokenElements.forEach(el => {
            const token = el.textContent;
            if (token.includes(pattern)) {
                el.style.border = '2px solid yellow';
            } else {
                el.style.border = 'none';
            }
        });
    }

    /**
     * Export current visualization as data
     */
    exportData() {
        return {
            tokens: this.tokens,
            generationSteps: this.generationSteps,
            timestamp: new Date().toISOString()
        };
    }

    /**
     * Create a snapshot of current visualization
     */
    snapshot() {
        return {
            html: this.container.innerHTML,
            tokens: [...this.tokens]
        };
    }
}
