from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from macbrain.cancellation import CancellationToken, OperationCancelled
from macbrain.config import Settings
from macbrain.prompts import build_system_prompt


GEMINI_UNAVAILABLE_FOR_NEW_USERS = {
    "gemini-2.5-flash",
    "gemini-2.5-pro",
}

GEMINI_PREFERRED_MODELS = [
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3-pro-preview",
]


class ContextWindowExceeded(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int | None = None,
        context_size: int | None = None,
    ) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.context_size = context_size


class LMStudioClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        default_headers = {}
        if settings.provider == "openrouter":
            default_headers = {
                "HTTP-Referer": "https://localhost/macbrain",
                "X-OpenRouter-Title": "MacBrain",
            }
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.request_timeout,
            default_headers=default_headers or None,
        )
        self._resolved_model: str | None = settings.model
        self._native_tools_available: bool | None = None
        self._recovered_unavailable_model = False

    def list_models(self) -> list[str]:
        catalog = self.model_catalog()
        if catalog:
            return [str(item["id"]) for item in catalog]
        return []

    def model_catalog(self) -> list[dict[str, Any]]:
        try:
            if self.settings.provider == "gemini":
                return self._gemini_model_catalog()
            if self.settings.provider == "openrouter":
                return self._openrouter_model_catalog()
            if self.settings.provider == "ollama":
                return self._ollama_model_catalog()
            if self.settings.provider == "mlx":
                return self._mlx_model_catalog()
        except (httpx.HTTPError, ValueError) as exc:
            raise RuntimeError(
                f"No pude listar modelos de {self.settings.provider}: {exc}"
            ) from exc
        try:
            response = self.client.models.list()
        except (APIConnectionError, APITimeoutError, APIStatusError) as exc:
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
        return [
            {
                "id": item.id,
                "name": getattr(item, "owned_by", None) or "",
                "context_length": None,
                "source": self.settings.provider,
            }
            for item in response.data
        ]

    def _gemini_model_catalog(self) -> list[dict[str, Any]]:
        headers = {"x-goog-api-key": self.settings.api_key}
        models: list[dict[str, Any]] = []
        page_token = ""
        while True:
            params: dict[str, str | int] = {"pageSize": 1000}
            if page_token:
                params["pageToken"] = page_token
            response = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers=headers,
                params=params,
                timeout=min(self.settings.request_timeout, 20),
            )
            response.raise_for_status()
            payload = response.json()
            for item in payload.get("models", []):
                name = str(item.get("name", "")).removeprefix("models/")
                methods = item.get("supportedGenerationMethods") or []
                if methods and "generateContent" not in methods:
                    continue
                models.append(
                    {
                        "id": name,
                        "name": item.get("displayName") or name,
                        "context_length": item.get("inputTokenLimit"),
                        "source": "gemini",
                    }
                )
            page_token = str(payload.get("nextPageToken") or "")
            if not page_token:
                return _sort_gemini_models(models)

    def _openrouter_model_catalog(self) -> list[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        response = httpx.get(
            "https://openrouter.ai/api/v1/models",
            headers=headers,
            timeout=min(self.settings.request_timeout, 20),
        )
        response.raise_for_status()
        payload = response.json()
        return [
            {
                "id": item.get("id"),
                "name": item.get("name") or item.get("id"),
                "context_length": item.get("context_length"),
                "source": "openrouter",
            }
            for item in payload.get("data", [])
            if item.get("id")
        ]

    def _ollama_model_catalog(self) -> list[dict[str, Any]]:
        api_root = self.settings.base_url.removesuffix("/v1")
        response = httpx.get(
            f"{api_root}/api/tags",
            timeout=min(self.settings.request_timeout, 10),
        )
        response.raise_for_status()
        payload = response.json()
        return [
            {
                "id": item.get("model") or item.get("name"),
                "name": item.get("name") or item.get("model"),
                "context_length": None,
                "source": "ollama",
                "size": item.get("size"),
            }
            for item in payload.get("models", [])
            if item.get("model") or item.get("name")
        ]

    def _mlx_model_catalog(self) -> list[dict[str, Any]]:
        default_model = self.settings.model
        catalog_defaults = [
            "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
            "mlx-community/Qwen2.5-14B-Instruct-4bit",
            "mlx-community/DeepSeek-R1-Distill-Qwen-7B-4bit",
            "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        ]
        models: list[dict[str, Any]] = []
        if default_model:
            models.append({
                "id": default_model,
                "name": default_model.split("/")[-1],
                "context_length": self.settings.max_context_tokens,
                "source": "mlx",
            })
        for m in catalog_defaults:
            if m != default_model:
                models.append({
                    "id": m,
                    "name": m.split("/")[-1],
                    "context_length": 32768,
                    "source": "mlx",
                })
        return models

    def resolve_model(self, *, refresh: bool = False) -> str:
        if self._resolved_model and not refresh:
            return self._resolved_model
        if self.settings.provider == "mlx" and not self.settings.model:
            self._resolved_model = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
            return self._resolved_model
        models = self.list_models()
        if not models:
            raise RuntimeError(
                f"{self.settings.provider} no reportó modelos. Revisa proveedor, API key o servidor."
            )
        self._resolved_model = models[0]
        return self._resolved_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None = None,
        on_delta: Callable[[str], None] | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        if self.settings.provider == "mlx":
            return self._complete_mlx(
                messages,
                tools,
                cancellation_token=cancellation_token,
                on_delta=on_delta,
                temperature=temperature,
            )

        protocol = self.settings.tool_protocol
        if protocol == "json" or (protocol == "auto" and self._native_tools_available is False):
            return self._complete_json_protocol(
                messages,
                tools,
                cancellation_token=cancellation_token,
                on_delta=on_delta,
                temperature=temperature,
            )

        try:
            decision = self._complete_native(
                messages,
                tools,
                cancellation_token=cancellation_token,
                on_delta=on_delta,
                temperature=temperature,
            )
            self._native_tools_available = True
            return decision
        except APIStatusError as exc:
            if self._recover_unavailable_model(exc):
                decision = self._complete_native(
                    messages,
                    tools,
                    cancellation_token=cancellation_token,
                    on_delta=on_delta,
                    temperature=temperature,
                )
                self._native_tools_available = True
                return decision
            context_error = _parse_context_window_error(str(exc))
            if context_error is not None:
                raise context_error from exc
            if protocol != "auto" or exc.status_code not in {400, 404, 422}:
                raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
            self._native_tools_available = False
            return self._complete_json_protocol(
                messages,
                tools,
                cancellation_token=cancellation_token,
                on_delta=on_delta,
                temperature=temperature,
            )
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc

    def _recover_unavailable_model(self, exc: APIStatusError) -> bool:
        if (
            self._recovered_unavailable_model
            or self.settings.provider != "gemini"
            or not _is_unavailable_model_error(exc)
        ):
            return False
        current = self._resolved_model or self.settings.model
        try:
            candidates = self.list_models()
        except RuntimeError:
            return False
        for model in candidates:
            if model and model != current:
                self._resolved_model = model
                self._recovered_unavailable_model = True
                return True
        return False

    def _complete_native(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None,
        on_delta: Callable[[str], None] | None,
        temperature: float,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if self.settings.max_response_tokens is not None:
            request["max_tokens"] = self.settings.max_response_tokens

        stream = self.client.chat.completions.create(**request)
        content_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        try:
            for chunk in stream:
                if cancellation_token is not None:
                    cancellation_token.raise_if_cancelled()
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                    if on_delta is not None:
                        on_delta(delta.content)
                for call in delta.tool_calls or []:
                    entry = calls.setdefault(
                        call.index,
                        {"id": "", "name": "", "arguments": ""},
                    )
                    if call.id:
                        entry["id"] += call.id
                    if call.function is not None:
                        if call.function.name:
                            entry["name"] += call.function.name
                        if call.function.arguments:
                            entry["arguments"] += call.function.arguments
        except OperationCancelled:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
            raise
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

        if calls:
            parsed_calls: list[dict[str, Any]] = []
            for index in sorted(calls):
                item = calls[index]
                try:
                    arguments = json.loads(item["arguments"] or "{}")
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"El modelo generó argumentos inválidos para {item['name']}: {exc}"
                    ) from exc
                parsed_calls.append(
                    {
                        "id": item["id"] or f"call_{index}",
                        "tool": item["name"],
                        "arguments": arguments,
                    }
                )
            return {
                "type": "tools",
                "calls": parsed_calls,
                "content": "".join(content_parts).strip(),
                "protocol": "native",
            }

        return {
            "type": "final",
            "message": "".join(content_parts).strip(),
            "protocol": "native",
        }

    def _complete_json_protocol(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None,
        on_delta: Callable[[str], None] | None,
        temperature: float,
    ) -> dict[str, Any]:
        legacy_schemas = [item.get("function", item) for item in tools]
        json_messages = list(messages)
        if json_messages and json_messages[0].get("role") == "system":
            json_messages[0] = {
                "role": "system",
                "content": build_system_prompt(legacy_schemas, json_protocol=True),
            }
        request: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": json_messages,
            "temperature": temperature,
            "stream": True,
        }
        if self.settings.max_response_tokens is not None:
            request["max_tokens"] = self.settings.max_response_tokens

        try:
            stream = self.client.chat.completions.create(**request)
            parts: list[str] = []
            try:
                for chunk in stream:
                    if cancellation_token is not None:
                        cancellation_token.raise_if_cancelled()
                    if not chunk.choices:
                        continue
                    text = chunk.choices[0].delta.content or ""
                    parts.append(text)
                    if text and on_delta is not None:
                        on_delta(text)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        except APIStatusError as exc:
            if self._recover_unavailable_model(exc):
                return self._complete_json_protocol(
                    messages,
                    tools,
                    cancellation_token=cancellation_token,
                    on_delta=on_delta,
                    temperature=temperature,
                )
            context_error = _parse_context_window_error(str(exc))
            if context_error is not None:
                raise context_error from exc
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
        return _extract_json_object("".join(parts))

    def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Compatibility entry point used by older callers and tests."""
        return self._complete_json_protocol(
            messages,
            [],
            cancellation_token=None,
            on_delta=None,
            temperature=temperature,
        )

    def complete_text(
        self,
        messages: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None = None,
        temperature: float = 0.1,
    ) -> str:
        if self.settings.provider == "mlx":
            return self._complete_mlx_text(
                messages,
                cancellation_token=cancellation_token,
                temperature=temperature,
            )

        request: dict[str, Any] = {
            "model": self.settings.fast_model or self.resolve_model(),
            "messages": messages,
            "temperature": temperature,
        }
        if self.settings.max_response_tokens is not None:
            request["max_tokens"] = self.settings.max_response_tokens
        try:
            response = self.client.chat.completions.create(**request)
        except APIStatusError as exc:
            context_error = _parse_context_window_error(str(exc))
            if context_error is not None:
                raise context_error from exc
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise RuntimeError(_format_openai_error(exc, self.settings.base_url)) from exc
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        return (response.choices[0].message.content or "").strip()

    def _complete_mlx(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None = None,
        on_delta: Callable[[str], None] | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        model_name = self.resolve_model()
        model, tokenizer = _load_mlx_model(model_name)
        try:
            import mlx_lm
        except ImportError as exc:
            raise RuntimeError(
                "El proveedor MLX requiere instalar mlx-lm en Apple Silicon: pip install mlx-lm"
            ) from exc

        json_messages = list(messages)
        legacy_schemas = [item.get("function", item) for item in tools]
        if json_messages and json_messages[0].get("role") == "system":
            json_messages[0] = {
                "role": "system",
                "content": build_system_prompt(legacy_schemas, json_protocol=True),
            }
        else:
            json_messages.insert(0, {
                "role": "system",
                "content": build_system_prompt(legacy_schemas, json_protocol=True),
            })

        if hasattr(tokenizer, "apply_chat_template"):
            try:
                formatted_prompt = tokenizer.apply_chat_template(
                    json_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted_prompt = "\n".join(f"{m['role']}: {m['content']}" for m in json_messages)
        else:
            formatted_prompt = "\n".join(f"{m['role']}: {m['content']}" for m in json_messages)

        max_tokens = self.settings.max_response_tokens or 4096
        parts: list[str] = []
        for response in mlx_lm.stream_generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=max_tokens,
            temp=temperature,
        ):
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            chunk_text = response.text
            parts.append(chunk_text)
            if on_delta is not None and chunk_text:
                on_delta(chunk_text)

        full_output = "".join(parts)
        return _extract_json_object(full_output)

    def _complete_mlx_text(
        self,
        messages: list[dict[str, Any]],
        *,
        cancellation_token: CancellationToken | None = None,
        temperature: float = 0.1,
    ) -> str:
        model_name = self.settings.fast_model or self.resolve_model()
        model, tokenizer = _load_mlx_model(model_name)
        try:
            import mlx_lm
        except ImportError as exc:
            raise RuntimeError(
                "El proveedor MLX requiere instalar mlx-lm en Apple Silicon: pip install mlx-lm"
            ) from exc

        if hasattr(tokenizer, "apply_chat_template"):
            try:
                formatted_prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted_prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        else:
            formatted_prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        max_tokens = self.settings.max_response_tokens or 2048
        parts: list[str] = []
        for response in mlx_lm.stream_generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=max_tokens,
            temp=temperature,
        ):
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            parts.append(response.text)

        return "".join(parts).strip()

    def model_details(self) -> dict[str, Any]:
        model = self.resolve_model()
        if self.settings.provider != "lmstudio":
            return {"id": model, "context_length": self.settings.max_context_tokens}
        api_root = self.settings.base_url.removesuffix("/v1")
        try:
            response = httpx.get(
                f"{api_root}/api/v1/models",
                headers={"Authorization": f"Bearer {self.settings.api_key}"},
                timeout=min(self.settings.request_timeout, 10),
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:
            return {"id": model, "context_length": self.settings.max_context_tokens}
        for item in payload.get("models", []):
            item_id = item.get("id") or item.get("key")
            if item_id != model:
                continue
            instances = item.get("loaded_instances") or []
            context_length = (
                instances[0].get("config", {}).get("context_length")
                if instances
                else item.get("max_context_length")
            )
            return {
                "id": model,
                "context_length": context_length or self.settings.max_context_tokens,
                "trained_for_tool_use": item.get("capabilities", {}).get("trained_for_tool_use"),
                "vision": item.get("capabilities", {}).get("vision"),
            }
        return {"id": model, "context_length": self.settings.max_context_tokens}

    @staticmethod
    def estimate_tokens(value: str | list[dict[str, Any]] | dict[str, Any]) -> int:
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return count_tokens_bpe(value)


_MLX_MODELS_CACHE: dict[str, Any] = {}


def _load_mlx_model(model_name: str) -> tuple[Any, Any]:
    global _MLX_MODELS_CACHE
    if model_name in _MLX_MODELS_CACHE:
        return _MLX_MODELS_CACHE[model_name]
    try:
        import mlx_lm
    except ImportError as exc:
        raise RuntimeError(
            "El proveedor MLX requiere instalar mlx-lm en Apple Silicon: pip install mlx-lm"
        ) from exc

    model, tokenizer = mlx_lm.load(model_name)
    _MLX_MODELS_CACHE[model_name] = (model, tokenizer)
    return model, tokenizer


_BPE_ENCODER = None
_BPE_ENCODER_INITIALIZED = False


def _get_bpe_encoder() -> Any:
    global _BPE_ENCODER, _BPE_ENCODER_INITIALIZED
    if _BPE_ENCODER_INITIALIZED:
        return _BPE_ENCODER
    _BPE_ENCODER_INITIALIZED = True

    # 1. Primary: tiktoken (cl100k_base / gpt-4o BPE)
    try:
        import tiktoken
        try:
            _BPE_ENCODER = tiktoken.get_encoding("cl100k_base")
            return _BPE_ENCODER
        except Exception:
            _BPE_ENCODER = tiktoken.encoding_for_model("gpt-4o")
            return _BPE_ENCODER
    except Exception:
        pass

    # 2. Secondary fallback: Hugging Face tokenizers
    try:
        import tokenizers
        try:
            _BPE_ENCODER = tokenizers.Tokenizer.from_pretrained("gpt2")
            return _BPE_ENCODER
        except Exception:
            pass
    except Exception:
        pass

    _BPE_ENCODER = None
    return None


def count_tokens_bpe(text: str) -> int:
    """Exact BPE token counter using tiktoken/tokenizers with defensive heuristic fallback."""
    encoder = _get_bpe_encoder()
    if encoder is not None:
        try:
            if hasattr(encoder, "encode"):
                encoded = encoder.encode(text)
                if hasattr(encoded, "ids"):
                    return max(1, len(encoded.ids))
                if isinstance(encoded, list):
                    return max(1, len(encoded))
        except Exception:
            pass

    # Defensive fallback when no tokenizer library is available
    return max(1, math.ceil(len(text.encode("utf-8")) / 3.5))


def _format_openai_error(exc: Exception, base_url: str) -> str:
    if isinstance(exc, APIConnectionError):
        return (
            f"No pude conectar con el proveedor OpenAI-compatible en {base_url}. "
            "Revisa el proveedor, el servidor local o tu conexión."
        )
    if isinstance(exc, APITimeoutError):
        return (
            f"El proveedor tardó demasiado en responder desde {base_url}. "
            "Puedes subir LM_STUDIO_TIMEOUT_SECONDS en .env o usar un modelo más rápido."
        )
    if isinstance(exc, APIStatusError):
        return f"El proveedor respondió con HTTP {exc.status_code}: {exc.message}"
    return str(exc)


def _sort_gemini_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    visible = [
        model for model in models
        if str(model.get("id", "")) not in GEMINI_UNAVAILABLE_FOR_NEW_USERS
    ]
    preferred = {model: index for index, model in enumerate(GEMINI_PREFERRED_MODELS)}

    def sort_key(model: dict[str, Any]) -> tuple[int, int, str]:
        model_id = str(model.get("id", ""))
        if model_id in preferred:
            return (0, preferred[model_id], model_id)
        latest_rank = 0 if "latest" in model_id else 1
        return (1, latest_rank, model_id)

    return sorted(visible, key=sort_key)


def _is_unavailable_model_error(exc: APIStatusError) -> bool:
    if exc.status_code != 404:
        return False
    text = str(exc).lower()
    return "no longer available" in text or "is not found for api version" in text


def _parse_context_window_error(text: str) -> ContextWindowExceeded | None:
    normalized = " ".join(text.split())
    lowered = normalized.lower()
    if not any(
        marker in lowered
        for marker in (
            "exceeds the available context size",
            "exceed_context_size",
            "context length exceeded",
            "maximum context length",
            "too many tokens",
        )
    ):
        return None

    prompt_match = re.search(r"request\s*\((\d+)\s+tokens?\)", lowered)
    context_match = re.search(r"context size\s*\((\d+)\s+tokens?\)", lowered)
    if context_match is None:
        context_match = re.search(r"(?:n_ctx|max(?:imum)? context length)\D{0,20}(\d+)", lowered)
    prompt_tokens = int(prompt_match.group(1)) if prompt_match else None
    context_size = int(context_match.group(1)) if context_match else None
    detail = "La petición superó la ventana de contexto del modelo."
    if prompt_tokens and context_size:
        detail = f"La petición usó {prompt_tokens} tokens y el modelo admite {context_size}."
    return ContextWindowExceeded(
        detail,
        prompt_tokens=prompt_tokens,
        context_size=context_size,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise RuntimeError(
                "El modelo no respondió con JSON válido. Prueba el protocolo native o un modelo instructivo más capaz."
            ) from None
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise RuntimeError("La respuesta JSON del modelo no es un objeto.")
    return parsed
