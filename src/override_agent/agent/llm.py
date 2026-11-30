"""Thin LLM client layer.

Internal message format = Anthropic Messages format (role + list of content blocks as plain dicts),
so swapping the transport never touches the agent code.

  AnthropicClient       Claude (needs ANTHROPIC_API_KEY)
  AzureOpenAIClient     Microsoft: models served through Azure OpenAI / Azure AI Foundry (API key + endpoint + deployment name)
  OpenAICompatClient    any OpenAI-compatible chat endpoint (company gateway, OpenAI, local server)
  ScriptedClient        returns pre-written responses: tests and offline demos, no network

Which one runs is chosen by the provider setting (config/agents.yaml `llm.provider` or env OVERRIDE_AGENT_PROVIDER).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class LLMResponse:
    blocks: list[dict]                    # {"type":"text","text"} | {"type":"tool_use","id","name","input"}
    stop_reason: str = "end_turn"         # end_turn | tool_use | max_tokens
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.blocks if b["type"] == "text").strip()

    @property
    def tool_uses(self) -> list[dict]:
        return [b for b in self.blocks if b["type"] == "tool_use"]


class LLMClient(Protocol):
    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


class AnthropicClient:
    def __init__(self, model: str, max_tokens: int = 4096, api_key: str | None = None, base_url: str | None = None):
        import anthropic                                         # imported lazily: optional dependency
        kwargs = {"api_key": api_key} if api_key else {}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = anthropic.Anthropic(**kwargs)
        self.model, self.max_tokens = model, max_tokens

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages)
        if tools:
            kwargs["tools"] = tools
        resp = self._client.messages.create(**kwargs)
        blocks = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return LLMResponse(blocks, resp.stop_reason or "end_turn", resp.usage.input_tokens, resp.usage.output_tokens)

    def ping(self) -> tuple[bool, str]:
        """Cheap credentials check for the 'Test connection' button."""
        try:
            r = self.create("Reply with the single word: ok", [{"role": "user", "content": [{"type": "text", "text": "ping"}]}], [])
            return True, f"Connected to Claude ({self.model})." + (f" Model said: {r.text[:40]}" if r.text else "")
        except Exception as e:
            return False, str(e)


# ------------------------------------------------------------------ OpenAI-style chat completions (Azure OpenAI, gateways)
def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Internal (Anthropic-style) messages -> OpenAI chat messages. tool_use becomes tool_calls, tool_result a 'tool' message."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        if m["role"] == "assistant":
            text_ = "".join(b["text"] for b in blocks if b["type"] == "text")
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}} for b in blocks if b["type"] == "tool_use"]
            msg: dict = {"role": "assistant", "content": text_ or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in blocks:
                if b["type"] == "tool_result":
                    content = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": content})
                elif b["type"] == "text":
                    out.append({"role": "user", "content": b["text"]})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def from_openai_response(data: dict) -> LLMResponse:
    choice = data["choices"][0]
    msg = choice.get("message", {})
    blocks: list[dict] = []
    if msg.get("content"):
        blocks.append({"type": "text", "text": msg["content"]})
    for call in msg.get("tool_calls") or []:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {"_raw": fn.get("arguments")}
        except ValueError:
            args = {"_raw": fn.get("arguments")}                 # the tool will answer with an error and the model can retry
        blocks.append({"type": "tool_use", "id": call.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                       "name": fn.get("name", ""), "input": args})
    finish = choice.get("finish_reason")
    stop = "tool_use" if (msg.get("tool_calls") or finish == "tool_calls") else "max_tokens" if finish == "length" else "end_turn"
    usage = data.get("usage") or {}
    return LLMResponse(blocks, stop, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))


class OpenAICompatClient:
    """Chat-completions client over plain HTTPS (standard library only)."""

    def __init__(self, url: str, headers: dict, model: str | None = None, max_tokens: int = 4096,
                 timeout: float = 120.0, retries: int = 2, label: str = "OpenAI-compatible"):
        self.url, self.headers, self.model, self.max_tokens = url, headers, model, max_tokens
        self.timeout, self.retries, self.label = timeout, retries, label

    def _post(self, body: dict) -> dict:
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **self.headers})
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:400]
                last = RuntimeError(f"{self.label} returned HTTP {e.code}: {detail}")
                if e.code not in (408, 429, 500, 502, 503, 504):
                    break                                            # a wrong key / endpoint / deployment will not fix itself
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = RuntimeError(f"could not reach {self.label}: {getattr(e, 'reason', e)}")
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        raise last or RuntimeError("request failed")

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        body: dict = {"messages": to_openai_messages(system, messages), "max_completion_tokens": self.max_tokens}
        if self.model:
            body["model"] = self.model
        if tools:
            body["tools"] = to_openai_tools(tools)
        return from_openai_response(self._post(body))

    def ping(self) -> tuple[bool, str]:
        """Cheap credentials check for the 'Test connection' button."""
        try:
            r = self.create("Reply with the single word: ok", [{"role": "user", "content": [{"type": "text", "text": "ping"}]}], [])
            return True, f"Connected to {self.label}." + (f" Model said: {r.text[:40]}" if r.text else "")
        except Exception as e:
            return False, str(e)


class AzureOpenAIClient(OpenAICompatClient):
    """Azure OpenAI / Azure AI Foundry: the models behind Microsoft's Copilot products, with an API key.

    endpoint   https://<your-resource>.openai.azure.com
    deployment the NAME YOU GAVE the model deployment (not the model family)
    """

    def __init__(self, endpoint: str, deployment: str, api_key: str, api_version: str = "2024-10-21", max_tokens: int = 4096, **kw):
        base = endpoint.rstrip("/")
        url = f"{base}/openai/deployments/{urllib.parse.quote(deployment)}/chat/completions?api-version={urllib.parse.quote(api_version)}"
        super().__init__(url, {"api-key": api_key}, None, max_tokens, label="Azure OpenAI", **kw)
        self.deployment = deployment


# ------------------------------------------------------------------ choosing the provider
PROVIDERS = {"anthropic": "Claude (Anthropic)", "azure_openai": "Microsoft (Azure OpenAI)", "openai_compatible": "OpenAI-compatible"}


def provider_name(cfg) -> str:
    p = (_env("OVERRIDE_AGENT_PROVIDER") or cfg.llm.provider or "anthropic").lower().replace("-", "_")
    return {"azure": "azure_openai", "copilot": "azure_openai", "microsoft": "azure_openai",
            "openai": "openai_compatible"}.get(p, p)


# ------------------------------------------------------------------ where keys come from (never from the UI)
# 1. environment variables (always win)
# 2. config/secrets.yaml           (gitignored; copy config/secrets.example.yaml)   or the file in env OVERRIDE_AGENT_SECRETS
# 3. a .env file in the project root (KEY=value lines; gitignored)
_PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
_SECRETS_CACHE: dict | None = None


def _read_dotenv(path) -> dict:
    out = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip().removeprefix("export ").strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def load_secrets(refresh: bool = False) -> dict:
    """Keys and endpoints kept in files, so nobody has to paste them into the app."""
    global _SECRETS_CACHE
    if _SECRETS_CACHE is not None and not refresh:
        return _SECRETS_CACHE
    from pathlib import Path
    import yaml
    found: dict = {}
    env_file = os.environ.get("OVERRIDE_AGENT_SECRETS")
    candidates = [Path(env_file)] if env_file else [_PROJECT_ROOT / "config" / "secrets.yaml", Path.cwd() / "config" / "secrets.yaml"]
    for c in candidates:
        if c.exists():
            try:
                data = yaml.safe_load(c.read_text(encoding="utf-8")) or {}
                found.update({str(k): str(v) for k, v in data.items() if v not in (None, "")})
            except Exception:
                pass
            break
    if not env_file:
        for c in (_PROJECT_ROOT / ".env", Path.cwd() / ".env"):
            if c.exists():
                for k, v in _read_dotenv(c).items():
                    found.setdefault(k, v)
                break
    _SECRETS_CACHE = found
    return found


def _env(name: str) -> str:
    return (os.environ.get(name) or load_secrets().get(name) or "").strip()


def model_label(cfg) -> str:
    """What the status line in the app shows, e.g. 'Claude (Anthropic) · claude-sonnet-5-5'."""
    prov = provider_name(cfg)
    if prov == "azure_openai":
        name = _env(cfg.llm.azure.deployment_env) or "(deployment not set)"
    elif prov == "openai_compatible":
        name = _env(cfg.llm.openai_compatible.model_env) or "(model not set)"
    else:
        name = _env("OVERRIDE_AGENT_MODEL") or cfg.llm.model
    return f"{PROVIDERS.get(prov, prov)} · {name}"


def missing_settings(cfg, provider: str | None = None) -> list[str]:
    """What still has to be provided for the provider to work (empty = ready)."""
    prov = provider or provider_name(cfg)
    if prov == "azure_openai":
        a = cfg.llm.azure
        need = [(a.api_key_env, "API key"), (a.endpoint_env, "endpoint"), (a.deployment_env, "deployment name")]
    elif prov == "openai_compatible":
        o = cfg.llm.openai_compatible
        need = [(o.api_key_env, "API key"), (o.model_env, "model name")]
    else:
        need = [(cfg.llm.api_key_env, "API key")]
    return [label for env, label in need if not _env(env)]


def make_client(cfg, offline: bool = False, provider: str | None = None):
    """A client for the chosen provider if it is fully configured, else None (callers fall back to rule-based output)."""
    if offline:
        return None
    prov = provider or provider_name(cfg)
    if missing_settings(cfg, prov):
        return None
    if prov == "azure_openai":
        a = cfg.llm.azure
        return AzureOpenAIClient(_env(a.endpoint_env), _env(a.deployment_env), _env(a.api_key_env),
                                 _env("AZURE_OPENAI_API_VERSION") or a.api_version, cfg.llm.max_tokens)
    if prov == "openai_compatible":
        o = cfg.llm.openai_compatible
        base = (_env(o.base_url_env) or "https://api.openai.com/v1").rstrip("/")
        return OpenAICompatClient(f"{base}/chat/completions", {"Authorization": f"Bearer {_env(o.api_key_env)}"},
                                  _env(o.model_env), cfg.llm.max_tokens, label="OpenAI-compatible endpoint")
    return AnthropicClient(_env("OVERRIDE_AGENT_MODEL") or cfg.llm.model, cfg.llm.max_tokens, _env(cfg.llm.api_key_env))


# ------------------------------------------------------------------ scripted client (tests / demos)
def text(t: str) -> dict:
    return {"type": "text", "text": t}


def tool_use(name: str, input: dict | None = None, id: str | None = None) -> dict:
    return {"type": "tool_use", "id": id or f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": input or {}}


def reply(*blocks: dict, stop: str | None = None, tokens: tuple[int, int] = (100, 50)) -> LLMResponse:
    stop = stop or ("tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
    return LLMResponse(list(blocks), stop, *tokens)


@dataclass
class ScriptedClient:
    """Feeds responses in order. An item may be an LLMResponse or a callable(system, messages, tools)."""
    script: list
    calls: list[dict] = field(default_factory=list)

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": [t["name"] for t in tools]})
        if not self.script:
            raise RuntimeError("ScriptedClient ran out of responses")
        nxt = self.script.pop(0)
        return nxt(system, messages, tools) if callable(nxt) else nxt
