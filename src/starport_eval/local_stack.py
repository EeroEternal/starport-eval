"""Self-contained local Mock XEngine + Mock Nebula + REAL Starport Node & Gateway stack.

Lets developers run full TLS, auth, SSE, tool-calling, prefix-cache, `starport observe`,
AgentX, and real `pi`/`dsh`/`builtin` benchmarks against the actual compiled `starport`
Rust binary without needing live GPUs.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import secrets
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import request as urlrequest


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def generate_tls_bundle(out_dir: Path) -> tuple[Path, Path, Path]:
    """Generate a self-signed CA and leaf server cert covering 127.0.0.1 and localhost."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_key = out_dir / "ca.key"
    ca_pem = out_dir / "ca.pem"
    srv_key = out_dir / "server.key"
    srv_csr = out_dir / "server.csr"
    srv_pem = out_dir / "server.pem"
    ext_cfg = out_dir / "ext.cnf"

    ext_cfg.write_text(
        "[v3_ext]\n"
        "basicConstraints=CA:FALSE\n"
        "keyUsage=digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_pem),
            "-days",
            "2",
            "-subj",
            "/CN=starport-eval-ca",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(srv_key),
            "-out",
            str(srv_csr),
            "-subj",
            "/CN=127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(srv_csr),
            "-CA",
            str(ca_pem),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(srv_pem),
            "-days",
            "2",
            "-extfile",
            str(ext_cfg),
            "-extensions",
            "v3_ext",
        ],
        check=True,
        capture_output=True,
    )
    return ca_pem, srv_pem, srv_key


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockXEngineState:
    """Simulates XEngine with per-replica prefix-cache tracking, arithmetic, needle, and coding tools."""

    def __init__(
        self,
        model: str,
        *,
        cold_prefill_ms_per_ktok: float = 35.0,
        warm_prefill_ms: float = 4.0,
        tpot_ms: float = 2.0,
    ) -> None:
        self.model = model
        self.cold_prefill_ms_per_ktok = cold_prefill_ms_per_ktok
        self.warm_prefill_ms = warm_prefill_ms
        self.tpot_ms = tpot_ms
        self._lock = threading.Lock()
        self._cached_prefixes: set[str] = set()

    def _prefix_blocks(self, messages: list[dict[str, Any]]) -> list[str]:
        """Chunk serialized message history into deterministic 256-char prefix hashes."""
        serialized = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        block_size = 256
        blocks: list[str] = []
        acc = hashlib.sha256()
        for i in range(0, len(serialized), block_size):
            acc.update(serialized[i : i + block_size].encode("utf-8"))
            blocks.append(acc.hexdigest()[:16])
        return blocks

    def evaluate_prefix_cache(self, messages: list[dict[str, Any]]) -> tuple[int, int]:
        blocks = self._prefix_blocks(messages)
        prompt_tokens = max(16, sum(len(str(m.get("content") or "").split()) for m in messages) * 4 // 3)
        if not blocks:
            return prompt_tokens, 0
        with self._lock:
            matched = 0
            for b in blocks:
                if b in self._cached_prefixes:
                    matched += 1
                else:
                    break
            for b in blocks:
                self._cached_prefixes.add(b)
        cached_tokens = int(prompt_tokens * (matched / len(blocks)))
        return prompt_tokens, min(prompt_tokens, cached_tokens)

    def plan_reply(self, body: dict[str, Any]) -> tuple[str, list[dict[str, Any]] | None, str]:
        """Return (content, tool_calls, finish_reason) deterministically for gate/agentx/coding tasks."""
        messages: list[dict[str, Any]] = body.get("messages") or []
        tools: list[dict[str, Any]] = body.get("tools") or []
        tool_names = {
            (t.get("function") or {}).get("name")
            for t in tools
            if isinstance(t, dict)
        }
        last_msg = messages[-1] if messages else {}
        all_text = "\n".join(str(m.get("content") or "") for m in messages)

        # 1. Gate tool-call roundtrip
        if "get_build_token" in tool_names:
            if last_msg.get("role") == "tool":
                m = re.search(r"SP-BUILD-\d+", str(last_msg.get("content") or ""))
                tok = m.group(0) if m else "SP-BUILD-0000"
                return f"The build token is {tok}.", None, "stop"
            return (
                "",
                [
                    {
                        "id": "call_gate_1",
                        "type": "function",
                        "function": {
                            "name": "get_build_token",
                            "arguments": json.dumps({"component": "starport-gateway"}),
                        },
                    }
                ],
                "tool_calls",
            )

        # 2. Coding agent tasks (supports builtin, pi, and dsh tool schemas)
        if "rate_limiter.py" in all_text and tools:
            return self._solve_token_bucket_step(messages, tools)

        # 3. Arithmetic checks
        last_content = str(last_msg.get("content") or "")
        if "17 + 25" in last_content or "6 * 7" in last_content:
            return "42", None, "stop"
        if "2+2" in last_content or "2 + 2" in last_content:
            return "4", None, "stop"

        # 4. Needle-in-haystack passkey check
        passkey_match = re.search(r"STARPORT-(?:PASSKEY|LABEL)-[A-F0-9]+", all_text)
        if passkey_match:
            return passkey_match.group(0), None, "stop"

        # 5. AgentX synthetic trace reply sized close to max_tokens
        max_tok = max(8, min(192, int(body.get("max_tokens") or 48)))
        words = ["ok", "verified", "kv", "prefix", "route", "slot", "stream", "done"]
        reply = " ".join(words[i % len(words)] for i in range(max_tok))
        return reply, None, "stop"

    def _solve_token_bucket_step(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]] | None, str]:
        """Deterministic 2-step coding agent solver compatible with builtin/pi/dsh write tools."""
        fixed_code = (
            '"""Sliding-window & token-bucket limiter for inference tenants."""\n\n'
            "from __future__ import annotations\n\n\n"
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:\n"
            "        if capacity <= 0 or refill_per_sec <= 0:\n"
            '            raise ValueError("capacity and refill_per_sec must be positive")\n'
            "        self.capacity = float(capacity)\n"
            "        self.refill_per_sec = float(refill_per_sec)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_ts = float(now)\n\n"
            "    def allow(self, cost: float, now: float) -> bool:\n"
            "        if cost <= 0:\n"
            '            raise ValueError("cost must be positive")\n'
            "        elapsed = max(0.0, now - self.last_ts)\n"
            "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)\n"
            "        if now > self.last_ts:\n"
            "            self.last_ts = now\n"
            "        if self.tokens >= cost:\n"
            "            self.tokens -= cost\n"
            "            return True\n"
            "        return False\n"
        )
        # Count how many tool results we already received
        tool_turns = sum(1 for m in messages if m.get("role") == "tool")
        if tool_turns >= 1:
            return "Fixed rate_limiter.py and verified all unit tests pass.", None, "stop"

        tool_map: dict[str, dict[str, Any]] = {}
        for t in tools:
            if isinstance(t, dict) and isinstance(t.get("function"), dict):
                fn = t["function"]
                if fn.get("name"):
                    tool_map[str(fn["name"])] = fn

        # Match whichever write tool the active harness exposes (builtin/pi/dsh)
        for candidate in ("write_file", "write", "Write"):
            if candidate in tool_map:
                fn_name = candidate
                props = ((tool_map[candidate].get("parameters") or {}).get("properties") or {})
                path_key = "file_path" if "file_path" in props else "path"
                args = {path_key: "rate_limiter.py", "content": fixed_code}
                return (
                    "",
                    [
                        {
                            "id": "call_fix_tb_1",
                            "type": "function",
                            "function": {"name": fn_name, "arguments": json.dumps(args)},
                        }
                    ],
                    "tool_calls",
                )

        bash_tool = next(
            (t for t in ("bash", "Bash", "shell", "execute_command") if t in tool_map),
            None,
        )
        if bash_tool:
            escaped = fixed_code.replace("'", "'\"'\"'")
            args = {"command": f"printf '%s' '{escaped}' > rate_limiter.py"}
            return (
                "",
                [
                    {
                        "id": "call_fix_tb_1",
                        "type": "function",
                        "function": {"name": bash_tool, "arguments": json.dumps(args)},
                    }
                ],
                "tool_calls",
            )
        return "No compatible file-write tool available.", None, "stop"


def _make_xengine_handler(state: MockXEngineState) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/ready":
                body = b'{"status":"ready"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                payload = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": state.model, "object": "model", "owned_by": "xengine"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            messages = body.get("messages") or []
            stream = bool(body.get("stream", False))

            prompt_tokens, cached_tokens = state.evaluate_prefix_cache(messages)
            uncached = max(0, prompt_tokens - cached_tokens)
            prefill_s = (
                state.warm_prefill_ms / 1000.0
                + (uncached / 1000.0) * (state.cold_prefill_ms_per_ktok / 1000.0)
            )
            time.sleep(min(0.25, prefill_s))

            content, tool_calls, finish_reason = state.plan_reply(body)
            comp_tokens = max(
                2,
                len(content.split()) if content else sum(
                    len(tc["function"]["arguments"]) // 4 for tc in (tool_calls or [])
                ),
            )
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }

            if not stream:
                msg_obj: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                payload = json.dumps(
                    {
                        "id": f"chatcmpl-{secrets.token_hex(6)}",
                        "object": "chat.completion",
                        "model": state.model,
                        "choices": [
                            {"index": 0, "message": msg_obj, "finish_reason": finish_reason}
                        ],
                        "usage": usage,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            cid = f"chatcmpl-{secrets.token_hex(6)}"

            def _send_sse(obj: dict[str, Any] | str) -> None:
                data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

            if tool_calls:
                for idx, tc in enumerate(tool_calls):
                    args_str = tc["function"]["arguments"]
                    mid = max(1, len(args_str) // 2)
                    _send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "model": state.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": tc["function"]["name"],
                                                    "arguments": args_str[:mid],
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    time.sleep(state.tpot_ms / 1000.0)
                    _send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "model": state.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "function": {"arguments": args_str[mid:]},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            else:
                tokens = content.split(" ")
                for i, tok in enumerate(tokens):
                    piece = tok if i == 0 else f" {tok}"
                    _send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "model": state.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": piece},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    if i < len(tokens) - 1:
                        time.sleep(state.tpot_ms / 1000.0)

            _send_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": state.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
            )
            _send_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "model": state.model,
                    "choices": [],
                    "usage": usage,
                }
            )
            _send_sse("[DONE]")

    return Handler


def _make_nebula_handler(
    *, model: str, expected_token: str, xengine_url: str
) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != f"Bearer {expected_token}":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                payload = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": model, "object": "model", "owned_by": "nebula"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            req = urlrequest.Request(
                f"{xengine_url}/v1/chat/completions",
                data=raw,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlrequest.urlopen(req, timeout=60) as upstream:
                ctype = upstream.headers.get("Content-Type", "application/json")
                self.send_response(upstream.status)
                self.send_header("Content-Type", ctype)
                if ctype.startswith("text/event-stream"):
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = upstream.readline()
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    body = upstream.read()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

    return Handler


@dataclass
class LocalStarportStack:
    root_dir: Path
    gateway_dir: Path
    node_dir: Path
    starport_bin: Path
    model: str
    gateway_url: str
    xengine_url: str
    ca_file: Path
    api_key: str
    _servers: list[_ThreadingHTTPServer]
    _procs: list[subprocess.Popen[bytes]]
    _tmpdir: tempfile.TemporaryDirectory[str]

    def close(self) -> None:
        for p in self._procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        for s in self._servers:
            s.shutdown()
            s.server_close()
        self._tmpdir.cleanup()

    def __enter__(self) -> LocalStarportStack:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def launch_local_starport_stack(
    *,
    starport_bin: Path,
    model: str = "qwen3-coder-demo",
    replicas: int = 1,
    capacity: int = 8,
    rpm: int = 600,
    tenant_concurrency: int = 16,
) -> LocalStarportStack:
    """Boot Mock XEngine(s) + Mock Nebula(s) + REAL Starport Node + REAL Starport Gateway over TLS."""
    if not starport_bin.exists():
        raise FileNotFoundError(
            f"Starport binary not found at {starport_bin}. Build it with `cargo build` in ~/dev/starport."
        )

    tmpdir = tempfile.TemporaryDirectory(prefix="starport-eval-stack-")
    root = Path(tmpdir.name)
    node_dir = root / "node"
    gw_dir = root / "gateway"
    node_dir.mkdir()
    gw_dir.mkdir()

    servers: list[_ThreadingHTTPServer] = []
    procs: list[subprocess.Popen[bytes]] = []
    nebula_token = secrets.token_hex(32)
    node_key = secrets.token_hex(32)
    node_backends: list[dict[str, Any]] = []
    first_xengine_url = ""

    try:
        for idx in range(max(1, replicas)):
            xe_port = _free_port()
            nb_port = _free_port()
            xe_url = f"http://127.0.0.1:{xe_port}"
            nb_url = f"http://127.0.0.1:{nb_port}"
            if idx == 0:
                first_xengine_url = xe_url

            xe_state = MockXEngineState(model=model)
            xe_srv = _ThreadingHTTPServer(("127.0.0.1", xe_port), _make_xengine_handler(xe_state))
            threading.Thread(target=xe_srv.serve_forever, daemon=True).start()
            servers.append(xe_srv)

            nb_srv = _ThreadingHTTPServer(
                ("127.0.0.1", nb_port),
                _make_nebula_handler(model=model, expected_token=nebula_token, xengine_url=xe_url),
            )
            threading.Thread(target=nb_srv.serve_forever, daemon=True).start()
            servers.append(nb_srv)

            node_backends.append(
                {
                    "id": f"local-rep-{idx + 1}",
                    "model": model,
                    "gpu": "mock-gpu",
                    "capacity": capacity,
                    "url": nb_url,
                    "engine": xe_url,
                }
            )

        node_ca, _, _ = generate_tls_bundle(node_dir)
        gw_ca, _, _ = generate_tls_bundle(gw_dir)
        node_ca_in_gw = gw_dir / "node-ca.pem"
        node_ca_in_gw.write_bytes(node_ca.read_bytes())

        node_port = _free_port()
        gw_port = _free_port()

        (node_dir / "config.json").write_text(
            json.dumps(
                {
                    "bind": "127.0.0.1",
                    "port": node_port,
                    "keys": {"gateway": node_key},
                    "backends": node_backends,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (gw_dir / "config.json").write_text(
            json.dumps(
                {
                    "bind": "127.0.0.1",
                    "port": gw_port,
                    "meter": True,
                    "keys": {},
                    "rpm": rpm,
                    "concurrency": tenant_concurrency,
                    "backends": [
                        {
                            "id": "node-1",
                            "model": model,
                            "gpu": "mock-gpu",
                            "capacity": capacity * max(1, replicas),
                            "url": f"https://127.0.0.1:{node_port}",
                            "ca": "node-ca.pem",
                            "token": node_key,
                            "weight": 100,
                        }
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Issue a real tenant key via `starport issue`
        issue_proc = subprocess.run(
            [str(starport_bin), "issue", "bench-tenant"],
            cwd=str(gw_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        api_key = issue_proc.stdout.strip()

        node_env = dict(os.environ)
        node_env["NEBULA_GATEWAY_TOKEN"] = nebula_token
        node_proc = subprocess.Popen(
            [str(starport_bin), "serve"],
            cwd=str(node_dir),
            env=node_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(node_proc)

        gw_proc = subprocess.Popen(
            [str(starport_bin), "serve"],
            cwd=str(gw_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        procs.append(gw_proc)

        gw_url = f"https://127.0.0.1:{gw_port}/v1"
        _wait_gateway_ready(gw_url, gw_ca, api_key, model, timeout_s=20.0)

        return LocalStarportStack(
            root_dir=root,
            gateway_dir=gw_dir,
            node_dir=node_dir,
            starport_bin=starport_bin,
            model=model,
            gateway_url=gw_url,
            xengine_url=f"{first_xengine_url}/v1",
            ca_file=gw_ca,
            api_key=api_key,
            _servers=servers,
            _procs=procs,
            _tmpdir=tmpdir,
        )
    except Exception:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for s in servers:
            s.shutdown()
            s.server_close()
        tmpdir.cleanup()
        raise


def _wait_gateway_ready(
    gw_url: str, ca_file: Path, api_key: str, model: str, timeout_s: float = 20.0
) -> None:
    import ssl

    import httpx

    ctx = ssl.create_default_context(cafile=str(ca_file))
    deadline = time.monotonic() + timeout_s
    last_err = ""
    with httpx.Client(verify=ctx, trust_env=False, timeout=3.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = client.get(
                    f"{gw_url}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if resp.status_code == 200:
                    data = resp.json().get("data") or []
                    if any(r.get("id") == model for r in data):
                        return
                    last_err = f"catalog empty: {data}"
                else:
                    last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.25)
    raise TimeoutError(f"Starport gateway did not become ready in {timeout_s}s: {last_err}")
