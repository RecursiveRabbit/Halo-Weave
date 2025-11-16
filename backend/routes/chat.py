from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse
import json
import logging
import os
import signal

from models.config import (
    GenerationRequest,
    GenerationResponse,
    GenerationConfig,
    AttentionConfig,
    ChatMessage
)
from services.text_generator import TextGenerator
from services.pruning_analyzer import PruningAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Global text generator instance
text_generator = TextGenerator()


@router.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    """
    Generate text with attention tracking (non-streaming).

    Returns complete response with all generation steps for replay.
    """
    try:
        # Use default configs if not provided
        gen_config = request.generation_config or GenerationConfig()
        attn_config = request.attention_config or AttentionConfig()

        # Generate
        generated_text, steps = text_generator.generate_complete(
            messages=request.messages,
            gen_config=gen_config,
            attn_config=attn_config,
            system_prompt=request.system_prompt
        )

        # Create response message
        response_message = ChatMessage(role="Qwen", content=generated_text)

        # Get final token attentions
        final_tokens = steps[-1].context_attentions if steps else []

        return GenerationResponse(
            message=response_message,
            tokens=final_tokens,
            generation_steps=steps
        )

    except Exception as e:
        logger.error(f"Error in generation: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws/generate")
async def websocket_generate(websocket: WebSocket):
    """
    WebSocket endpoint for streaming generation with real-time attention updates.

    Protocol:
    - Client sends: JSON with GenerationRequest data
    - Server sends: JSON with GenerationStep data for each generated token
    - Server sends: {"done": true} when generation is complete
    """
    await websocket.accept()
    logger.info("WebSocket connection established")

    try:
        while True:
            # Receive request
            data = await websocket.receive_text()
            request_data = json.loads(data)

            logger.info(f"Received generation request via WebSocket")

            # Parse request
            try:
                request = GenerationRequest(**request_data)
            except Exception as e:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": f"Invalid request format: {str(e)}"
                }, ensure_ascii=True))
                continue

            # Use default configs if not provided
            gen_config = request.generation_config or GenerationConfig()
            attn_config = request.attention_config or AttentionConfig()

            # Stream generation
            try:
                step_count = 0
                for step in text_generator.generate_streaming(
                    messages=request.messages,
                    gen_config=gen_config,
                    attn_config=attn_config,
                    system_prompt=request.system_prompt
                ):
                    # Send generation step as JSON
                    try:
                        step_data = step.model_dump()

                        # Replace NaN/Inf with null for JSON compatibility
                        def clean_nan(obj):
                            import math
                            if isinstance(obj, dict):
                                return {k: clean_nan(v) for k, v in obj.items()}
                            elif isinstance(obj, list):
                                return [clean_nan(v) for v in obj]
                            elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
                                return 0.0  # Replace NaN/Inf with 0
                            return obj

                        step_data = clean_nan(step_data)

                        # Use manual JSON encoding to ensure proper escaping
                        message = json.dumps({
                            "type": "step",
                            "data": step_data
                        }, ensure_ascii=True)

                        # Log first message to debug
                        if step_count == 0:
                            logger.info(f"First message sample (first 300 chars): {message[:300]}")

                        await websocket.send_text(message)
                        step_count += 1
                        if step_count % 10 == 0:
                            logger.info(f"Sent {step_count} steps to client")
                    except Exception as json_err:
                        logger.error(f"Error serializing step {step_count}: {json_err}")
                        logger.error(f"Step data: {step}")
                        logger.error(f"Problematic message: {message if 'message' in locals() else 'N/A'}")
                        continue

                # Pruning check: if max_context_tokens is set and we're over limit, prune sentences
                if request.max_context_tokens is not None:
                    active_token_count = text_generator.conversation_state.get_active_token_count()

                    if active_token_count > request.max_context_tokens:
                        logger.info(f"Token count ({active_token_count}) exceeds limit ({request.max_context_tokens}), starting pruning")

                        # Import PruningAnalyzer
                        from services.pruning_analyzer import PruningAnalyzer
                        analyzer = PruningAnalyzer()

                        # Prune until we're back under the limit
                        pruning_iteration = 0
                        while active_token_count > request.max_context_tokens and pruning_iteration < 100:  # Safety limit
                            # Get active tokens only (exclude deleted)
                            active_tokens = [t for t in text_generator.conversation_state.tokens if not t.deleted]

                            if not active_tokens:
                                logger.warning("No active tokens left to prune!")
                                break

                            # Aggregate by sentence and find lowest brightness
                            sentences = analyzer.aggregate_by_sentence(active_tokens)

                            if not sentences:
                                logger.warning("No sentences found to prune!")
                                break

                            # Sort by max_attention (lowest first)
                            sorted_sentences = sorted(sentences.items(), key=lambda x: x[1]["max_attention"])

                            # Get the dimmest sentence
                            (turn_id, sentence_id, message_role), sent_data = sorted_sentences[0]

                            # Prune it
                            tokens_deleted = text_generator.conversation_state.prune_sentence(
                                turn_id=turn_id,
                                sentence_id=sentence_id,
                                message_role=message_role
                            )

                            # Send pruning event to UI
                            await websocket.send_text(json.dumps({
                                "type": "pruning",
                                "turn_id": turn_id,
                                "sentence_id": sentence_id,
                                "message_role": message_role,
                                "tokens_deleted": tokens_deleted,
                                "max_brightness": sent_data["max_attention"],
                                "sentence_text": sent_data["text"][:100]  # Preview
                            }, ensure_ascii=True))

                            # Update count
                            active_token_count = text_generator.conversation_state.get_active_token_count()
                            logger.info(f"Pruned sentence (turn={turn_id}, sent={sentence_id}): {tokens_deleted} tokens, now at {active_token_count} tokens")

                            pruning_iteration += 1

                        if pruning_iteration >= 100:
                            logger.error("Hit pruning iteration safety limit!")

                # Send completion signal
                await websocket.send_text(json.dumps({"type": "done"}, ensure_ascii=True))
                logger.info(f"Generation completed, sent {step_count} total steps")

                logger.info("Generation completed successfully")

            except Exception as e:
                logger.error(f"Error during streaming generation: {e}", exc_info=True)
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "error": str(e)
                }, ensure_ascii=True))

    except WebSocketDisconnect:
        logger.info("WebSocket connection closed by client")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "error": str(e)
            }, ensure_ascii=True))
        except:
            pass


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": text_generator.current_model_name,
        "device": text_generator.device
    }


@router.post("/load_model")
async def load_model(model_name: str):
    """
    Pre-load a model to avoid loading delay on first request.

    Args:
        model_name: HuggingFace model identifier
    """
    try:
        text_generator.load_model(model_name)
        return {
            "status": "success",
            "model": model_name,
            "device": text_generator.device
        }
    except Exception as e:
        logger.error(f"Error loading model: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reset_tracker")
async def reset_tracker():
    """
    Reset the attention tracker (clear accumulated attention history).

    Call this when starting a new conversation.
    """
    if text_generator.attention_tracker is not None:
        text_generator.attention_tracker.reset()
    return {"status": "success", "message": "Attention tracker reset"}


@router.post("/restart")
async def restart_server():
    """
    Restart the backend server to free CUDA memory and reload models.

    This is useful when switching models to avoid CUDA OOM errors from stacking models.
    """
    logger.info("Restart requested - shutting down server...")

    # Send response first
    import asyncio
    response = {"status": "success", "message": "Server restarting..."}

    # Schedule shutdown after returning response
    async def delayed_shutdown():
        await asyncio.sleep(0.5)
        os.kill(os.getpid(), signal.SIGTERM)

    asyncio.create_task(delayed_shutdown())
    return response


@router.get("/sentence_brightness")
async def get_sentence_brightness():
    """
    Get all sentences ordered by max brightness (attention score).

    Returns for each sentence:
    - text: reconstructed sentence text
    - turn_id: conversation turn number
    - sentence_id: sentence number within turn
    - message_role: role that generated this sentence
    - max_brightness: peak attention_score in sentence (current)
    - peak_raw_attention: peak raw attention value from most recent updates
    - token_count: number of tokens in sentence

    Sorted by max_brightness descending (brightest first).
    """
    try:
        # Check if we have a conversation state
        if text_generator.conversation_state is None:
            return JSONResponse(
                status_code=400,
                content={"error": "No conversation state available. Generate some text first."}
            )

        tokens = text_generator.conversation_state.tokens

        if not tokens:
            return JSONResponse(
                status_code=400,
                content={"error": "No tokens in conversation state"}
            )

        # Use PruningAnalyzer to aggregate by sentence
        analyzer = PruningAnalyzer()
        sentences = analyzer.aggregate_by_sentence(tokens)

        # Build result list with required fields
        result = []
        for (turn_id, sentence_id, message_role), data in sentences.items():
            # Get peak raw attention from tokens in this sentence
            peak_raw = max(
                token.raw_attention.get("value", 0.0) if isinstance(token.raw_attention, dict) else 0.0
                for token in data["tokens"]
            )

            # Check if this sentence is deleted (all tokens deleted)
            all_deleted = all(token.deleted for token in data["tokens"])
            any_deleted = any(token.deleted for token in data["tokens"])

            result.append({
                "text": data["text"],
                "turn_id": turn_id,
                "sentence_id": sentence_id,
                "message_role": message_role,
                "max_brightness": data["max_attention"],  # Full precision
                "peak_raw_attention": peak_raw,  # Full precision
                "token_count": data["token_count"],
                "deleted": all_deleted,  # True if entire sentence is deleted
                "partially_deleted": any_deleted and not all_deleted  # True if some tokens deleted
            })

        # Sort by max_brightness descending (brightest first)
        result.sort(key=lambda x: x["max_brightness"], reverse=True)

        logger.info(f"Returning brightness data for {len(result)} sentences")

        return {
            "total_sentences": len(result),
            "total_tokens": len(tokens),
            "sentences": result
        }

    except Exception as e:
        logger.error(f"Error generating sentence brightness report: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/raw_tokens")
async def get_raw_tokens():
    """
    Get the raw token list including deleted tokens.

    This returns the complete conversation state with all tokens,
    including those marked as deleted. Useful for export and analysis.

    Returns:
        {
            "total_tokens": int,
            "active_tokens": int,
            "deleted_tokens": int,
            "tokens": List[TokenAttention]  # Full list with deleted flags
        }
    """
    try:
        if text_generator.conversation_state is None:
            return JSONResponse(
                status_code=400,
                content={"error": "No conversation state available. Generate some text first."}
            )

        tokens = text_generator.conversation_state.tokens

        if not tokens:
            return JSONResponse(
                status_code=400,
                content={"error": "No tokens in conversation state"}
            )

        # Count active vs deleted
        deleted_count = sum(1 for t in tokens if t.deleted)
        active_count = len(tokens) - deleted_count

        # Convert tokens to dict format for JSON serialization
        token_dicts = [token.model_dump() for token in tokens]

        logger.info(f"Returning raw token data: {len(tokens)} total, {active_count} active, {deleted_count} deleted")

        return {
            "total_tokens": len(tokens),
            "active_tokens": active_count,
            "deleted_tokens": deleted_count,
            "tokens": token_dicts
        }

    except Exception as e:
        logger.error(f"Error getting raw tokens: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
