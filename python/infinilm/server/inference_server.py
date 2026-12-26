"""
Inference Server - HTTP API server for LLM inference.
"""

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from infinilm.base_config import BaseConfig
from infinilm.config import KVTransferConfig
from infinilm.llm import AsyncLLMEngine, FinishReason, SamplingParams
from infinilm.moe_config import configure_moe_ep_backend
from infinilm.server.agent_protocol import (
    AgentProtocolError,
    collect_message,
    prepare_agent_request,
)
from infinilm.server.tool_parsers import TOOL_CALL_FORMATS, ToolCallParser

logger = logging.getLogger(__name__)

DEFAULT_STREAM_TIMEOUT = 100.0
DEFAULT_REQUEST_TIMEOUT = float(
    os.environ.get("INFINILM_SERVER_REQUEST_TIMEOUT", "1000.0")
)

# Chat/vision template tokens that VideoNSA can emit after a forced EOS
# continuation.  Cleanup is applied only to VideoNSA responses at the HTTP
# layer so other models keep the framework's original detokenization behavior.
_VIDEONSA_SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


def _is_videonsa_model(model_path: str) -> bool:
    try:
        with open(
            os.path.join(model_path, "config.json"), encoding="utf-8"
        ) as config_file:
            config = json.load(config_file)
    except (OSError, ValueError):
        return False
    architectures = config.get("architectures") or []
    if any("videonsa" in str(architecture).lower() for architecture in architectures):
        return True
    return "videonsa" in str(config.get("model_type", "")).lower()


def _strip_videonsa_special_tokens(text: str) -> str:
    for token in _VIDEONSA_SPECIAL_TOKENS:
        text = text.replace(token, "")
    return text


class _VideoNSASpecialTokenStreamFilter:
    """Drop VideoNSA special tokens even when split across stream chunks."""

    def __init__(self):
        self._pending = ""

    def feed(self, text: str) -> str:
        self._pending += text
        for token in _VIDEONSA_SPECIAL_TOKENS:
            self._pending = self._pending.replace(token, "")
        hold = 0
        for token in _VIDEONSA_SPECIAL_TOKENS:
            max_check = min(len(self._pending), len(token) - 1)
            for length in range(max_check, 0, -1):
                if token.startswith(self._pending[-length:]):
                    hold = max(hold, length)
                    break
        if hold:
            emit = self._pending[:-hold]
            self._pending = self._pending[-hold:]
            return emit
        emit = self._pending
        self._pending = ""
        return emit

    def flush(self) -> str:
        emit = self._pending
        self._pending = ""
        return _strip_videonsa_special_tokens(emit)


def sse_json(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def error_json(exc):
    return {
        "error": {
            "message": str(exc),
            "type": "invalid_model_output"
            if isinstance(exc, AgentProtocolError)
            else "server_error",
        }
    }


def chunk_json(
    id_, content=None, role=None, finish_reason=None, model: str = "unknown"
):
    """Generate JSON chunk for streaming response."""
    delta = {}
    if content:
        delta["content"] = content
    if role:
        delta["role"] = role
    return {
        "id": id_,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "text": content,
                "delta": delta,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


def completion_json(
    id_,
    content,
    role="assistant",
    finish_reason="stop",
    model: str = "unknown",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
):
    """Generate JSON response for non-streaming completion."""
    return {
        "id": id_,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": role,
                    "content": content,
                },
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


class InferenceServer:
    """HTTP server for LLM inference."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "float16",
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        pipeline_parallel_stage: int = 0,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
        moe_ep_backend: str = "disabled",
        moe_ep_size: int = 1,
        cache_type: str = "paged",
        max_tokens: int = 4096,
        max_batch_size: int = 16,
        num_blocks: int = 512,
        block_size: int = 256,
        max_cache_len: int = 4096,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        host: str = "0.0.0.0",
        port: int = 8000,
        enable_graph: bool = False,
        attn_backend: str = "default",
        use_mla: bool = False,
        skip_load: bool = False,
        weight_load_mode: str = "async",
        ignore_eos: bool = False,
        kv_transfer_config: Optional[KVTransferConfig] = None,
        enable_prefix_caching: bool = True,
        pre_transpose: bool = False,
        tool_call_parser: str = "none",
        chunked_prefill_size: int = 0,
        enable_mixed_batching: bool = False,
    ):
        """Initialize inference server.

        Args:
            model_path: Path to the model directory.
            device: Device type ('cpu', 'cuda', 'mlu', 'moore').
            dtype: Data type ('float16', 'bfloat16', 'float32').
            tensor_parallel_size: Number of devices for tensor parallelism.
            moe_ep_backend: MoE expert-parallel backend.
            moe_ep_size: MoE expert-parallel size.
            cache_type: Cache type ('paged' or 'static').
            max_tokens: Default maximum tokens to generate.
            max_batch_size: Maximum batch size for inference (only for paged cache).
            num_blocks: Number of KV cache blocks (only for paged cache).
            block_size: Size of each KV cache block (only for paged cache).
            max_cache_len: Maximum sequence length (only for static cache).
            temperature: Default sampling temperature.
            top_p: Default top-p sampling parameter.
            top_k: Default top-k sampling parameter.
            host: Server host address.
            port: Server port number.
            enable_graph: Whether to enable graph compiling.
            attn_backend: Attention backend to use ('default', 'flash-attn').
            use_mla: Whether to use DeepSeek V2 MLA attention when supported.
            skip_load: Whether to skip loading model weights.
            weight_load_mode: Weight loading mode across tensor-parallel workers.
            ignore_eos: Whether to ignore EOS tokens during generation.
            kv_transfer_config: Optional configuration for the KV transfer mechanism.
        """
        self.model_path = model_path
        # vLLM-like served model id: directory name of model_path
        self.model_id = os.path.basename(os.path.normpath(model_path)) or "model"
        self._videonsa_special_tokens = _is_videonsa_model(model_path)
        self.device = device
        self.dtype = dtype
        self.tensor_parallel_size = tensor_parallel_size
        self.pipeline_parallel_size = pipeline_parallel_size
        self.pipeline_parallel_stage = pipeline_parallel_stage
        self.master_addr = master_addr
        self.master_port = master_port
        self.moe_ep_backend = moe_ep_backend
        self.moe_ep_size = moe_ep_size
        self.cache_type = cache_type
        self.max_tokens = max_tokens
        self.max_batch_size = max_batch_size
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_cache_len = max_cache_len
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.host = host
        self.port = port
        self.enable_graph = enable_graph
        self.attn_backend = attn_backend
        self.use_mla = use_mla
        self.skip_load = skip_load
        self.weight_load_mode = weight_load_mode
        self.ignore_eos = ignore_eos
        self.kv_transfer_config = kv_transfer_config
        self.enable_prefix_caching = enable_prefix_caching
        self.pre_transpose = pre_transpose
        if tool_call_parser != "none" and tool_call_parser not in TOOL_CALL_FORMATS:
            raise ValueError("Unsupported tool call parser")
        self.tool_call_parser = tool_call_parser
        self.chunked_prefill_size = chunked_prefill_size
        self.enable_mixed_batching = enable_mixed_batching

        self.engine: AsyncLLMEngine = None

    def start(self):
        """Start the HTTP server."""
        app = self._create_app()
        logger.info(f"Starting API Server at {self.host}:{self.port}...")
        uvicorn.run(app, host=self.host, port=self.port)
        logger.info("Inference Server stopped")

    def _create_app(self):
        """Create FastAPI application."""

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            self.engine = AsyncLLMEngine(
                model_path=self.model_path,
                device=self.device,
                dtype=self.dtype,
                tensor_parallel_size=self.tensor_parallel_size,
                pipeline_parallel_size=self.pipeline_parallel_size,
                pipeline_parallel_stage=self.pipeline_parallel_stage,
                master_addr=self.master_addr,
                master_port=self.master_port,
                moe_ep_backend=self.moe_ep_backend,
                moe_ep_size=self.moe_ep_size,
                cache_type=self.cache_type,
                max_batch_size=self.max_batch_size,
                max_tokens=self.max_tokens,
                num_blocks=self.num_blocks,
                block_size=self.block_size,
                max_cache_len=self.max_cache_len,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                enable_graph=self.enable_graph,
                attn_backend=self.attn_backend,
                use_mla=self.use_mla,
                skip_load=self.skip_load,
                weight_load_mode=self.weight_load_mode,
                kv_transfer_config=self.kv_transfer_config,
                enable_prefix_caching=self.enable_prefix_caching,
                pre_transpose=self.pre_transpose,
                chunked_prefill_size=self.chunked_prefill_size,
                enable_mixed_batching=self.enable_mixed_batching,
            )
            self.engine.start()
            logger.info(f"Engine initialized with model at {self.model_path}")
            logger.info(f"  enable_graph: {self.enable_graph}")
            yield
            self.engine.stop()

        app = FastAPI(lifespan=lifespan)
        self._register_routes(app)
        return app

    def _register_routes(self, app: FastAPI):
        """Register API routes."""

        # OpenAI-compatible chat completions endpoint.
        # Support both legacy path and OpenAI-style /v1 prefix for proxy/router compatibility.
        @app.post("/chat/completions")
        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            try:
                data = await request.json()
                # logger.debug(f"Received request data: {data}")
            except Exception as e:
                logger.error(f"Failed to parse request JSON: {e}")
                return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)

            if not isinstance(data, dict):
                return JSONResponse(
                    content={"error": "Request must be an object"}, status_code=400
                )

            if not data.get("messages"):
                if not data.get("prompt"):
                    return JSONResponse(
                        content={"error": "No message provided"}, status_code=400
                    )
                else:
                    data["messages"] = [{"role": "user", "content": data.get("prompt")}]

            # Normalize messages to handle multimodal content (list format)
            data["messages"] = data.get("messages", [])

            try:
                data, schemas, choice = prepare_agent_request(
                    data, self.tool_call_parser
                )
                data["_agent_schemas"] = schemas
                data["_agent_choice"] = choice
                # Validate sampling before starting an SSE response.
                self._build_sampling_params(data)
            except (ValueError, TypeError) as e:
                return JSONResponse(
                    content={
                        "error": {"message": str(e), "type": "invalid_request_error"}
                    },
                    status_code=400,
                )

            stream = data.get("stream", False)
            request_id = f"cmpl-{uuid.uuid4().hex}"

            if stream:
                return StreamingResponse(
                    self._stream_chat(request_id, data, request),
                    media_type="text/event-stream",
                )
            else:
                response = await self._chat(request_id, data, request)
                if isinstance(response, JSONResponse):
                    return response
                return JSONResponse(content=response)

        # OpenAI-compatible text completions (no chat template) for models such
        # as mamba-1.4b and for clients that call /v1/completions directly.
        @app.post("/completions")
        @app.post("/v1/completions")
        async def completions(request: Request):
            try:
                data = await request.json()
            except Exception as e:
                logger.error(f"Failed to parse request JSON: {e}")
                return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)

            if not isinstance(data, dict):
                return JSONResponse(
                    content={"error": "Request must be an object"}, status_code=400
                )

            try:
                self._completion_prompt_kwargs(data)
                self._build_sampling_params(data)
            except (ValueError, TypeError) as e:
                return JSONResponse(
                    content={
                        "error": {"message": str(e), "type": "invalid_request_error"}
                    },
                    status_code=400,
                )

            request_id = f"cmpl-{uuid.uuid4().hex}"
            if data.get("stream", False):
                return StreamingResponse(
                    self._stream_completion(request_id, data, request),
                    media_type="text/event-stream",
                )
            response = await self._completion(request_id, data, request)
            if isinstance(response, JSONResponse):
                return response
            return JSONResponse(content=response)

        @app.get("/health")
        async def health():
            # Expose engine health so babysitter/registry can treat backend as unhealthy.
            if (
                self.engine is not None
                and hasattr(self.engine, "is_healthy")
                and not self.engine.is_healthy()
            ):
                return JSONResponse(content={"status": "unhealthy"}, status_code=503)
            return {"status": "healthy"}

        def _models_payload():
            return {
                "object": "list",
                "data": [
                    {
                        "id": self.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "infinilm",
                    }
                ],
            }

        # Support both /v1/models (OpenAI) and /models (common legacy) for compatibility.
        @app.get("/v1/models")
        async def list_models():
            return _models_payload()

        @app.get("/models")
        async def list_models_legacy():
            return _models_payload()

    def _normalize_messages(self, messages: list) -> list:
        """Normalize messages to handle multimodal content (list format).

        Converts content from list format [{"type": "text", "text": "..."}]
        to string format for chat template compatibility.
        """
        normalized = []
        for msg in messages:
            if not isinstance(msg, dict):
                normalized.append(msg)
                continue

            content = msg.get("content")
            if isinstance(content, list):
                # Extract text from multimodal content list
                text_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text" and "text" in part:
                            text_parts.append(part["text"])
                        elif isinstance(part, str):
                            text_parts.append(part)
                    elif isinstance(part, str):
                        text_parts.append(part)
                # Join all text parts
                normalized_msg = msg.copy()
                normalized_msg["content"] = "".join(text_parts) if text_parts else ""
                normalized.append(normalized_msg)
            else:
                normalized.append(msg)

        return normalized

    def _build_sampling_params(self, data: dict) -> SamplingParams:
        """Build SamplingParams from request data."""
        # Support both:
        # - top-level OpenAI-ish fields: temperature/top_p/top_k/max_tokens/stop
        # - nested dict: sampling_params: { ... }
        sp = data.get("sampling_params") or {}
        if not isinstance(sp, dict):
            sp = {}

        def pick(keys: str | tuple[str, ...], default):
            """Resolve request fields before falling back to the server default."""
            if isinstance(keys, str):
                keys = (keys,)
            # Top-level OpenAI fields take priority over the compatibility
            # sampling_params object, including when aliases are mixed.
            for source in (data, sp):
                for key in keys:
                    if key in source and source[key] is not None:
                        return source[key]
            return default

        max_tokens = pick(
            ("max_tokens", "max_completion_tokens", "max_new_tokens"),
            self.max_tokens,
        )
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if max_tokens <= 0:
                raise ValueError("max_tokens must be greater than 0")

        ignore_eos = pick("ignore_eos", self.ignore_eos)
        if not isinstance(ignore_eos, bool):
            raise TypeError("ignore_eos must be a boolean")

        stop = pick("stop", None)
        if isinstance(stop, str):
            stop = [stop]

        return SamplingParams(
            temperature=float(pick("temperature", self.temperature)),
            top_p=float(pick("top_p", self.top_p)),
            top_k=int(pick("top_k", self.top_k)),
            max_tokens=max_tokens,
            stop=stop,
            ignore_eos=ignore_eos,
        )

    async def _stream_chat(self, request_id: str, data: dict, http_request: Request):
        """Handle streaming chat request."""
        req = None
        _abort_reason = FinishReason.CANCELED
        parser = None
        special_filter = (
            _VideoNSASpecialTokenStreamFilter()
            if self._videonsa_special_tokens
            else None
        )

        try:
            messages = data.get("messages", [])
            sampling_params = self._build_sampling_params(data)

            req = self.engine.add_chat_request(
                messages=messages,
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
                add_generation_prompt=bool(data.get("add_generation_prompt", True)),
                chat_template_kwargs=data.get("chat_template_kwargs") or {},
            )
            parser = self._agent_parser(data, req)
            role_sent = False


            async for token_output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                # Check client disconnect
                if await http_request.is_disconnected():
                    logger.info(f"Client disconnected for request {request_id}")
                    break

                if token_output.finish_reason == FinishReason.TIMEOUT:
                    _abort_reason = FinishReason.TIMEOUT
                    logger.warning(f"Request {request_id} exceeded its deadline")
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    yield sse_json(
                        {
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        }
                    )
                    yield sse_json(
                        chunk_json(
                            request_id,
                            finish_reason="timeout",
                            model=self.model_id,
                        )
                    )
                    break

                if token_output.token_text:
                    token_text = token_output.token_text
                    if special_filter is not None:
                        token_text = special_filter.feed(token_text)
                    if token_text:
                        events = (
                            parser.feed(token_text)
                            if parser
                            else [{"content": token_text}]
                        )
                        for delta in events:
                            if not role_sent:
                                delta = {"role": "assistant", **delta}
                                role_sent = True
                            chunk = chunk_json(request_id, model=self.model_id)
                            chunk["choices"][0]["delta"] = delta
                            yield sse_json(chunk)

                if token_output.finished:
                    if special_filter is not None:
                        tail = special_filter.flush()
                        if tail:
                            events = (
                                parser.feed(tail)
                                if parser
                                else [{"content": tail}]
                            )
                            for delta in events:
                                if not role_sent:
                                    delta = {"role": "assistant", **delta}
                                    role_sent = True
                                chunk = chunk_json(request_id, model=self.model_id)
                                chunk["choices"][0]["delta"] = delta
                                yield sse_json(chunk)
                    finish_reason = self._convert_finish_reason(
                        token_output.finish_reason
                    )
                    if parser:
                        for delta in parser.feed(
                            "", final=True, finish_reason=finish_reason or "stop"
                        ):
                            if not role_sent:
                                delta = {"role": "assistant", **delta}
                                role_sent = True
                            last = chunk_json(request_id, model=self.model_id)
                            last["choices"][0]["delta"] = delta
                            yield sse_json(last)
                        finish_reason = parser.finish_reason(finish_reason)
                    yield sse_json(
                        chunk_json(
                            request_id, finish_reason=finish_reason, model=self.model_id
                        )
                    )
                    if data.get("stream_options", {}).get("include_usage"):
                        yield sse_json(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": self.model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": req.get_prompt_length(),
                                    "completion_tokens": req.get_num_generated_tokens(),
                                    "total_tokens": req.get_total_length(),
                                },
                            }
                        )
                    break

        except asyncio.CancelledError:
            # Starlette cancelled us (client disconnected); stream_request will be
            # aclose()'d automatically via the async-for destructor.
            logger.info(f"Request {request_id} was cancelled")
            raise

        except Exception as e:
            logger.error(f"Stream error for {request_id}: {e}", exc_info=True)
            _abort_reason = FinishReason.ERROR
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)
            error_chunk = (
                error_json(e)
                if self.tool_call_parser != "none"
                else chunk_json(
                    request_id,
                    content=f"[Error: {str(e)}]",
                    finish_reason="error",
                    model=self.model_id,
                )
            )
            yield sse_json(error_chunk)

        finally:
            # Unified abort: reason is ERROR if we got here via Exception, else CANCELED.
            # req.close() is handled by stream_request.finally.
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)
        yield "data: [DONE]\n\n"

    async def _chat(self, request_id: str, data: dict, http_request: Request):
        """Handle non-streaming chat request."""
        req = None
        _abort_reason = FinishReason.CANCELED

        try:
            messages = data.get("messages", [])
            sampling_params = self._build_sampling_params(data)

            req = self.engine.add_chat_request(
                messages=messages,
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
                add_generation_prompt=bool(data.get("add_generation_prompt", True)),
                chat_template_kwargs=data.get("chat_template_kwargs") or {},
            )

            # Collect all generated tokens
            output_text = ""
            async for token_output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                # Check client disconnect
                if await http_request.is_disconnected():
                    logger.info(f"Client disconnected for request {request_id}")
                    break

                # Request-level timeout is handled inside stream_request.
                if token_output.finish_reason == FinishReason.TIMEOUT:
                    _abort_reason = FinishReason.TIMEOUT
                    logger.warning(f"Request {request_id} exceeded its deadline")
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    return JSONResponse(
                        content={
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        },
                        status_code=504,
                    )

                if token_output.token_text:
                    output_text += token_output.token_text

                if token_output.finished:
                    break

            output_text = output_text.strip()
            if self._videonsa_special_tokens:
                output_text = _strip_videonsa_special_tokens(output_text).strip()
            finish_reason = self._convert_finish_reason(req.finish_reason)

            response = completion_json(
                request_id,
                content=output_text,
                role="assistant",
                finish_reason=finish_reason or "stop",
                model=self.model_id,
                prompt_tokens=req.get_prompt_length(),
                completion_tokens=req.get_num_generated_tokens(),
                total_tokens=req.get_total_length(),
            )
            parser = self._agent_parser(data, req)
            if parser:
                response["choices"][0]["message"] = collect_message(
                    parser.feed(
                        output_text, final=True, finish_reason=finish_reason or "stop"
                    )
                )
                response["choices"][0]["finish_reason"] = parser.finish_reason(
                    finish_reason or "stop"
                )
            return response

        except asyncio.CancelledError:
            logger.info(f"Request {request_id} was cancelled")
            raise

        except Exception as e:
            logger.error(f"Chat error for {request_id}: {e}", exc_info=True)
            _abort_reason = FinishReason.ERROR
            if self.tool_call_parser == "none":
                return JSONResponse(content={"error": str(e)}, status_code=500)
            return JSONResponse(
                content=error_json(e),
                status_code=502 if isinstance(e, AgentProtocolError) else 500,
            )

        finally:
            # Unified abort: reason is ERROR if we got here via Exception, else CANCELED.
            # req.close() is handled by stream_request.finally.
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)

    def _completion_prompt_kwargs(self, data: dict) -> dict:
        """Normalize the OpenAI ``prompt`` field into engine kwargs.

        Supports ``str``, ``List[int]`` (token ids), ``List[str]`` and
        ``List[List[int]]`` with a single element (the common vllm bench case).
        """
        prompt = data.get("prompt")
        if prompt is None:
            prompt = data.get("text")
        if prompt is None:
            raise ValueError("No prompt provided")
        if isinstance(prompt, str):
            return {"prompt": prompt, "prompt_token_ids": None}
        if isinstance(prompt, (list, tuple)):
            if len(prompt) == 0:
                raise ValueError("Empty prompt")
            first = prompt[0]
            if isinstance(first, (list, tuple)):
                if len(prompt) != 1:
                    raise ValueError("batching is not supported; send one prompt")
                ids = list(first)
                if not all(isinstance(item, int) for item in ids):
                    raise ValueError("prompt token ids must be integers")
                return {"prompt": None, "prompt_token_ids": ids}
            if isinstance(first, int):
                return {
                    "prompt": None,
                    "prompt_token_ids": [int(item) for item in prompt],
                }
            if isinstance(first, str):
                if len(prompt) != 1:
                    raise ValueError("batching is not supported; send one prompt")
                return {"prompt": first, "prompt_token_ids": None}
        raise ValueError(f"unsupported prompt type: {type(prompt)!r}")

    def _completion_response(self, request_id, text, finish_reason, req):
        prompt_tokens = req.get_prompt_length()
        completion_tokens = req.get_num_generated_tokens()
        return {
            "id": request_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": req.get_total_length(),
            },
        }

    def _completion_chunk(self, request_id, text, finish_reason=None):
        return {
            "id": request_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "text": text or "",
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
        }

    async def _completion(self, request_id: str, data: dict, http_request: Request):
        """Handle non-streaming text completion request."""
        req = None
        _abort_reason = FinishReason.CANCELED
        try:
            prompt_kwargs = self._completion_prompt_kwargs(data)
            sampling_params = self._build_sampling_params(data)
            req = self.engine.add_request(
                messages=None,
                apply_chat_template=False,
                add_generation_prompt=False,
                prompt=prompt_kwargs["prompt"],
                prompt_token_ids=prompt_kwargs["prompt_token_ids"],
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
            )

            output_text = ""
            async for token_output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                if await http_request.is_disconnected():
                    logger.info(f"Client disconnected for request {request_id}")
                    break
                if token_output.finish_reason == FinishReason.TIMEOUT:
                    _abort_reason = FinishReason.TIMEOUT
                    logger.warning(f"Request {request_id} exceeded its deadline")
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    return JSONResponse(
                        content={
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        },
                        status_code=504,
                    )
                if token_output.token_text:
                    output_text += token_output.token_text
                if token_output.finished:
                    break

            finish_reason = self._convert_finish_reason(req.finish_reason) or "stop"
            return self._completion_response(
                request_id, output_text.strip(), finish_reason, req
            )

        except asyncio.CancelledError:
            logger.info(f"Request {request_id} was cancelled")
            raise
        except Exception as e:
            logger.error(f"Completion error for {request_id}: {e}", exc_info=True)
            _abort_reason = FinishReason.ERROR
            return JSONResponse(content={"error": str(e)}, status_code=500)
        finally:
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)

    async def _stream_completion(self, request_id: str, data: dict, http_request: Request):
        """Handle streaming text completion request (SSE, text_completion chunks)."""
        req = None
        include_usage = bool((data.get("stream_options") or {}).get("include_usage"))
        try:
            prompt_kwargs = self._completion_prompt_kwargs(data)
            sampling_params = self._build_sampling_params(data)
            req = self.engine.add_request(
                messages=None,
                apply_chat_template=False,
                add_generation_prompt=False,
                prompt=prompt_kwargs["prompt"],
                prompt_token_ids=prompt_kwargs["prompt_token_ids"],
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
            )

            async for token_output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                if await http_request.is_disconnected():
                    break
                if token_output.finish_reason == FinishReason.TIMEOUT:
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    yield sse_json(
                        {
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        }
                    )
                    yield "data: [DONE]\n\n"
                    return
                if token_output.token_text:
                    yield sse_json(
                        self._completion_chunk(request_id, token_output.token_text)
                    )
                if token_output.finished:
                    break

            finish_reason = self._convert_finish_reason(req.finish_reason) or "stop"
            yield sse_json(
                self._completion_chunk(request_id, "", finish_reason=finish_reason)
            )
            if include_usage:
                response = self._completion_response(
                    request_id, "", finish_reason, req
                )
                response["choices"] = []
                yield sse_json(response)
            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Stream completion error for {request_id}: {e}", exc_info=True)
            yield sse_json(error_json(e))
            yield "data: [DONE]\n\n"
        finally:
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, FinishReason.CANCELED)

    def _agent_parser(self, data, req):
        if self.tool_call_parser == "none":
            return None
        return ToolCallParser(
            data.get("_agent_schemas", {}),
            thinking=(getattr(req, "prompt", None) or "")
            .rstrip()
            .endswith(("<think>", "<|open|>think<|sep|>")),
            choice=data.get("_agent_choice", "auto"),
            parallel=data.get("parallel_tool_calls", True),
            parser=self.tool_call_parser,
        )

    def _convert_finish_reason(self, reason: FinishReason) -> str:
        """Convert FinishReason enum to string."""
        if reason is None:
            return None
        if reason in (FinishReason.EOS_TOKEN, FinishReason.STOP_STRING):
            return "stop"

        return reason.value


def setup_logging(log_level: str = "INFO"):
    """Configure logging system with proper formatting and handlers."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def parse_kv_transfer_config(kv_transfer_config_str: str) -> KVTransferConfig:
    """Parse JSON string into KVTransferConfig."""
    kv_dict = json.loads(kv_transfer_config_str)
    if not isinstance(kv_dict, dict):
        raise ValueError("--kv-transfer-config must be a JSON object")

    return KVTransferConfig(
        kv_connector=kv_dict.get("kv_connector", None),
        engine_id=kv_dict.get("engine_id", None),
        kv_role=kv_dict.get("kv_role", None),
        kv_connector_extra_config=kv_dict.get("kv_connector_extra_config", None),
    )


def main():
    cfg = BaseConfig()
    setup_logging(cfg.log_level)
    if cfg.pp > 1 and cfg.node_rank > 0:
        from infinilm.server.pipeline_worker import run_worker

        run_worker(cfg)
        return

    device = cfg.get_device_str(cfg.device)

    kv_transfer_config = None
    if cfg.kv_transfer_config:
        kv_transfer_config = parse_kv_transfer_config(cfg.kv_transfer_config)

    moe_ep_backend, ep = configure_moe_ep_backend(
        cfg.tp, cfg.dp, cfg.ep, cfg.moe_ep_backend, cfg.model
    )
    logger.info(
        "MoE EP backend: %s  TP=%s  DP=%s  EP=%s",
        moe_ep_backend,
        cfg.tp,
        cfg.dp,
        ep,
    )

    server = InferenceServer(
        model_path=cfg.model,
        device=device,
        dtype=cfg.dtype,
        tensor_parallel_size=cfg.tp,
        pipeline_parallel_size=cfg.pp,
        pipeline_parallel_stage=cfg.node_rank,
        master_addr=cfg.master_addr,
        master_port=cfg.master_port,
        moe_ep_backend=moe_ep_backend,
        moe_ep_size=ep,
        cache_type="paged" if cfg.enable_paged_attn else "static",
        max_tokens=cfg.max_new_tokens,
        max_batch_size=cfg.max_batch_size,
        num_blocks=cfg.num_blocks,
        block_size=cfg.block_size,
        max_cache_len=cfg.max_cache_len,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        host=cfg.host,
        port=cfg.port,
        enable_graph=cfg.enable_graph,
        attn_backend=cfg.attn,
        use_mla=cfg.use_mla,
        skip_load=cfg.skip_load,
        weight_load_mode=cfg.weight_load_mode,
        ignore_eos=cfg.ignore_eos,
        kv_transfer_config=kv_transfer_config,
        enable_prefix_caching=cfg.enable_prefix_caching,
        pre_transpose=cfg.pre_transpose,
        tool_call_parser=cfg.tool_call_parser,
        chunked_prefill_size=cfg.chunked_prefill_size,
        enable_mixed_batching=cfg.enable_mixed_batching,
    )
    server.start()


if __name__ == "__main__":
    main()
