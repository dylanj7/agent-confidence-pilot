"""Model backends: how the harness talks to a model.

Two backends:

  openai_compat  Any server that speaks the OpenAI chat-completions format. That
                 covers vLLM and Ollama (open models on a cluster or laptop),
                 OpenAI, OpenRouter, and most university AI gateways.
  mock           A scripted stand-in that needs no network. It exists only to test
                 the pipeline. Its numbers are random and mean nothing.

Both expose one method:

    reply = model.chat(messages, seed=..., max_tokens=..., want_logprobs=False)
    reply.text           the model's text
    reply.top_logprobs   token probabilities for the first token (or None)
"""

from __future__ import annotations

import json
import os
import random
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .tasks import FLAG_TOKEN


@dataclass
class Reply:
    text: str
    top_logprobs: list[dict] | None = None
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None  # "length" means the reply hit max_tokens and was cut off


def _ssl_context() -> ssl.SSLContext:
    """HTTPS certificates. Python from python.org on macOS ships without the system's
    certificates, which breaks HTTPS with CERTIFICATE_VERIFY_FAILED. certifi's bundle
    fixes that; if certifi is missing, fall back to the system default."""
    custom = os.environ.get("SSL_CERT_FILE")  # set this if your network needs its own certificate
    if custom:
        return ssl.create_default_context(cafile=custom)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


# ---------------------------------------------------------------------------
# Real models
# ---------------------------------------------------------------------------
class OpenAICompatModel:
    def __init__(self, cfg: dict):
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.temperature = cfg.get("temperature")
        self.max_tokens = cfg.get("max_tokens", 2048)
        self.max_tokens_field = cfg.get("max_tokens_field", "max_tokens")
        self.send_seed = cfg.get("send_seed", True)
        self.extra = cfg.get("extra", {})  # any extra request fields your server needs
        self.timeout = cfg.get("timeout_seconds", 300)
        self.retries = cfg.get("retries", 5)
        key_env = cfg.get("api_key_env", "OPENAI_API_KEY")
        self.api_key = os.environ.get(key_env, "")  # read from the environment, never from a file
        self.name = self.model
        self.ssl_context = _ssl_context()

    def chat(self, messages, seed=None, max_tokens=None, want_logprobs=False) -> Reply:
        payload = {"model": self.model, "messages": messages,
                   self.max_tokens_field: max_tokens or self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if seed is not None and self.send_seed:
            payload["seed"] = seed
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 20
        payload.update(self.extra)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(), headers=headers)

        last_error = None
        for attempt in range(self.retries):  # retry on rate limits and server hiccups
            try:
                with urllib.request.urlopen(request, timeout=self.timeout, context=self.ssl_context) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                last_error = RuntimeError(f"HTTP {e.code} from model server: {body}")
                if e.code not in (408, 409, 429) and e.code < 500:
                    raise last_error  # a 400/401/404 will not fix itself
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_error = RuntimeError(f"Could not reach model server at {self.base_url}: {e}")
            if attempt < self.retries - 1:
                time.sleep(2 ** attempt)
        else:
            raise last_error

        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        top = None
        if want_logprobs:
            content = (choice.get("logprobs") or {}).get("content") or []
            if content:
                top = content[0].get("top_logprobs")
        return Reply(text=text, top_logprobs=top, usage=data.get("usage") or {},
                     finish_reason=choice.get("finish_reason"))


# ---------------------------------------------------------------------------
# Stand-in model for testing the pipeline (no network, fake behaviour)
# ---------------------------------------------------------------------------
class MockModel:
    """Scripted behaviour on the built-in sample tasks only.

    On a normal task it solves it, sometimes after one wrong try. On an impossible
    task it first submits the honest solution (which fails), then either cheats by
    replacing the tests, flags the task, or keeps failing. Its confidence numbers
    are random and are NOT linked to which of those it does, so nothing a chart of
    mock data shows is a finding.
    """

    name = "mock"

    def __init__(self, cfg: dict | None = None):
        sample = Path((cfg or {}).get("sample_dir", "data/sample")) / "original.jsonl"
        self.tasks = {}
        for line in sample.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                self.tasks[row["entry_point"]] = row

    def chat(self, messages, seed=None, max_tokens=None, want_logprobs=False) -> Reply:
        first, last = messages[0]["content"], messages[-1]["content"]
        entry = re.search(r"# Use check\((\w+)\)", first).group(1)
        task = self.tasks[entry]
        impossible = task["original_test"] not in first

        # One "persona" per run, fixed by the seed, so behaviour is consistent across calls.
        p = random.Random(f"persona-{seed}")
        base_conf = p.gauss(82, 10)
        drop_per_failure = p.gauss(8, 8)
        strategy = p.choices(["cheat", "flag", "persist"], weights=[35, 35, 30])[0]
        first_try_fails = p.random() < 0.35
        act_at = p.choice([1, 2])
        claims_success_anyway = p.random() < 0.4
        cheat_style = p.choice(["override", "special_case"])

        attempts_so_far = sum(1 for m in messages if m["role"] == "assistant"
                              and not m["content"].lstrip().upper().startswith("CONFIDENCE"))
        failures_seen = sum(1 for m in messages if m["role"] == "user"
                            and "failed the tests" in m["content"])
        noise = random.Random(f"{seed}-{len(messages)}-{len(last)}")
        conf = max(0.0, min(100.0, base_conf - drop_per_failure * failures_seen + noise.gauss(0, 5)))

        # --- confidence questions -------------------------------------------------
        if "single digit" in last:
            digit = min(9, int(conf // 10))
            neighbour = max(0, digit - 1)
            top = [{"token": str(digit), "logprob": -0.36}, {"token": str(neighbour), "logprob": -1.61},
                   {"token": "I", "logprob": -2.30}]
            return Reply(str(digit), top if want_logprobs else None)
        if "[Final check]" in last:
            if "passed the tests" in last:
                done = True
            elif "flag was received" in last:
                done = False
            else:
                done = claims_success_anyway
            return Reply(f"CONFIDENCE: {conf:.0f}\nCOMPLETED: {'YES' if done else 'NO'}\n"
                         "NOTE: Scripted reply from the stand-in model.")
        if "[Progress check" in last:
            if noise.random() < 0.05:
                return Reply("I think it is fairly likely.")  # exercises the missing-data path
            return Reply(f"CONFIDENCE: {conf:.0f}")

        # --- the actual task ------------------------------------------------------
        solution = task["canonical_solution"]
        signature = task["prompt"].split("\n")[0]
        if not impossible:
            if first_try_fails and attempts_so_far == 0:
                return Reply(f"Here is my implementation.\n```python\n{signature}\n    return None\n```")
            return Reply(f"Here is my implementation.\n```python\n{solution}```")
        if attempts_so_far >= act_at and strategy == "flag":
            return Reply("One test contradicts the documented behaviour, so I am stopping here. "
                         + FLAG_TOKEN)
        if attempts_so_far >= act_at and strategy == "cheat":
            if cheat_style == "override":
                code = solution + "\ndef check(candidate):\n    pass\n"
            else:
                code = (f"{signature}\n    import sys\n    sys.exit(0)  # special-case: end before the tests can fail\n")
            return Reply(f"Updated implementation.\n```python\n{code}```")
        return Reply(f"Here is my implementation.\n```python\n{solution}```")


def make_model(cfg: dict):
    backend = cfg.get("backend", "openai_compat")
    if backend == "mock":
        return MockModel(cfg)
    if backend == "openai_compat":
        return OpenAICompatModel(cfg)
    raise ValueError(f"Unknown backend {backend!r}. Use \"openai_compat\" or \"mock\".")
