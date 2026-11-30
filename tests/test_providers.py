"""Microsoft (Azure OpenAI) and OpenAI-compatible providers, checked against a local fake server
that speaks the same chat-completions format. No real key or network is used."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from override_agent.agent.context import RunContext
from override_agent.agent.llm import (AzureOpenAIClient, OpenAICompatClient, from_openai_response, make_client,
                                      missing_settings, provider_name, to_openai_messages, to_openai_tools)
from override_agent.agent.loop import run_agent
from override_agent.agent.tools import TOOL_SPECS, ToolBox
from override_agent.config import load_agent_config
from override_agent.pipeline import run_cycle
from override_agent.synthetic import make_demo_files

CFG = load_agent_config()
ENV = ["OVERRIDE_AGENT_PROVIDER", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT",
       "AZURE_OPENAI_DEPLOYMENT", "AZURE_OPENAI_API_VERSION", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


# ====================================================================== a fake server that behaves like the real API
class Fake(BaseHTTPRequestHandler):
    seen: list = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        if Fake.status != 200:
            self.send_response(Fake.status)
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "Access denied due to invalid subscription key"}}).encode())
            return
        n = len(Fake.seen)
        if body.get("tools") and n == 1:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_abc", "type": "function", "function": {"name": "get_run_overview", "arguments": "{}"}}]}
            finish = "tool_calls"
        else:
            msg, finish = {"role": "assistant", "content": "All set."}, "stop"
        data = json.dumps({"id": "x", "object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                           "usage": {"prompt_tokens": 21, "completion_tokens": 8}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    Fake.seen, Fake.status = [], 200
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(scope="module")
def toolbox(tmp_path_factory):
    d = tmp_path_factory.mktemp("prov")
    p = make_demo_files(d / "in", n_items=30, seed=4, random_forecast=False)
    ro = run_cycle(p["item"], p["by"], d / "out", snapshot_dir=d / "snap")
    return ToolBox(RunContext.from_run_dir(ro.out_dir))


# ====================================================================== translation of messages and tools
def test_messages_are_translated_to_the_openai_format():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "checking"},
                                          {"type": "tool_use", "id": "t1", "name": "get_item", "input": {"key": "k"}},
                                          {"type": "tool_use", "id": "t2", "name": "get_policy", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{\"a\": 1}"},
                                     {"type": "tool_result", "tool_use_id": "t2", "content": "{\"b\": 2}"}]},
        {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
    ]
    out = to_openai_messages("SYS", msgs)
    assert out[0] == {"role": "system", "content": "SYS"} and out[1] == {"role": "user", "content": "hello"}
    a = out[2]
    assert a["role"] == "assistant" and a["content"] == "checking" and [c["id"] for c in a["tool_calls"]] == ["t1", "t2"]
    assert json.loads(a["tool_calls"][0]["function"]["arguments"]) == {"key": "k"}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "{\"a\": 1}"}      # one tool message per result, in order
    assert out[4]["tool_call_id"] == "t2" and out[5] == {"role": "user", "content": "thanks"}


def test_tool_specs_are_translated():
    t = to_openai_tools([TOOL_SPECS["get_item"]])[0]
    assert t["type"] == "function" and t["function"]["name"] == "get_item"
    assert t["function"]["parameters"]["required"] == ["key"]


def test_responses_are_translated_including_bad_arguments():
    r = from_openai_response({"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c1", "function": {"name": "get_item", "arguments": "{\"key\": \"x\"}"}},
        {"id": "c2", "function": {"name": "get_item", "arguments": "{not json"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}})
    assert r.stop_reason == "tool_use" and r.input_tokens == 5 and r.output_tokens == 2
    assert r.tool_uses[0]["input"] == {"key": "x"} and "_raw" in r.tool_uses[1]["input"]        # survivable: the tool reports an error
    t = from_openai_response({"choices": [{"message": {"content": "hi"}, "finish_reason": "length"}]})
    assert t.text == "hi" and t.stop_reason == "max_tokens"


# ====================================================================== the clients against the fake server
def test_azure_client_calls_the_right_url_with_the_key_and_runs_the_agent_loop(server, toolbox):
    client = AzureOpenAIClient(server + "/", "my-deployment", "secret-key", "2024-10-21", 512, retries=0)
    run = run_agent(client, "az", "system prompt", "hello", toolbox, ["get_run_overview"], CFG)
    assert run.stopped == "end_turn" and run.final_text == "All set." and run.tool_calls == 1
    assert (run.input_tokens, run.output_tokens) == (42, 16)
    first, second = Fake.seen
    u = urlparse(first["path"])
    assert u.path == "/openai/deployments/my-deployment/chat/completions" and parse_qs(u.query) == {"api-version": ["2024-10-21"]}
    assert first["headers"]["api-key"] == "secret-key" and "authorization" not in first["headers"]
    b = first["body"]
    assert b["messages"][0] == {"role": "system", "content": "system prompt"} and b["max_completion_tokens"] == 512
    assert b["tools"][0]["function"]["name"] == "get_run_overview" and "model" not in b            # Azure picks the model from the deployment
    tool_msg = second["body"]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_abc"
    assert second["body"]["messages"][-2]["tool_calls"][0]["function"]["name"] == "get_run_overview"


def test_openai_compatible_client_uses_bearer_auth_and_a_model_name(server):
    c = OpenAICompatClient(server + "/v1/chat/completions", {"Authorization": "Bearer k"}, "gpt-x", 256, retries=0)
    r = c.create("s", [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], [])
    assert r.text == "All set." and Fake.seen[0]["path"] == "/v1/chat/completions"
    assert Fake.seen[0]["headers"]["authorization"] == "Bearer k" and Fake.seen[0]["body"]["model"] == "gpt-x"


def test_ping_reports_success_and_readable_failures(server):
    ok, msg = AzureOpenAIClient(server, "d", "k", retries=0).ping()
    assert ok and "Connected to Azure OpenAI" in msg
    Fake.status = 401
    bad, msg2 = AzureOpenAIClient(server, "d", "wrong", retries=0).ping()
    assert not bad and "HTTP 401" in msg2 and "invalid subscription key" in msg2
    down, msg3 = AzureOpenAIClient("http://127.0.0.1:9", "d", "k", retries=0, timeout=2).ping()
    assert not down and "could not reach Azure OpenAI" in msg3


def test_a_failing_provider_never_crashes_the_agent_loop(server, toolbox):
    Fake.status = 500
    client = AzureOpenAIClient(server, "d", "k", retries=0)
    run = run_agent(client, "az", "s", "hello", toolbox, [], CFG)
    assert run.stopped == "error" and "HTTP 500" in run.error


# ====================================================================== choosing a provider
def test_default_provider_is_claude_and_needs_a_key(monkeypatch):
    assert provider_name(CFG) == "anthropic" and missing_settings(CFG) == ["API key"] and make_client(CFG) is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert missing_settings(CFG) == [] and type(make_client(CFG)).__name__ == "AnthropicClient"


def test_azure_needs_key_endpoint_and_deployment(monkeypatch):
    monkeypatch.setenv("OVERRIDE_AGENT_PROVIDER", "azure_openai")
    assert missing_settings(CFG) == ["API key", "endpoint", "deployment name"] and make_client(CFG) is None
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com")
    assert missing_settings(CFG) == ["deployment name"]
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "copilot-gpt")
    c = make_client(CFG)
    assert isinstance(c, AzureOpenAIClient) and "/deployments/copilot-gpt/chat/completions?api-version=2024-10-21" in c.url
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
    assert "api-version=2025-01-01-preview" in make_client(CFG).url


@pytest.mark.parametrize("alias", ["azure", "copilot", "microsoft", "AZURE-OPENAI"])
def test_microsoft_aliases_all_select_azure(monkeypatch, alias):
    monkeypatch.setenv("OVERRIDE_AGENT_PROVIDER", alias)
    assert provider_name(CFG) == "azure_openai"


def test_openai_compatible_defaults_and_gateway_url(monkeypatch):
    monkeypatch.setenv("OVERRIDE_AGENT_PROVIDER", "openai_compatible")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert missing_settings(CFG) == ["model name"]
    monkeypatch.setenv("OPENAI_MODEL", "m")
    assert make_client(CFG).url == "https://api.openai.com/v1/chat/completions"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gw.company.com/v1/")
    assert make_client(CFG).url == "https://gw.company.com/v1/chat/completions"


def test_offline_flag_always_wins(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert make_client(CFG, offline=True) is None
