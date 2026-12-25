import http.server
import json
import socketserver
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from dynamiq.memory import Memory
from dynamiq.memory.backends import ClaudeMem
from dynamiq.memory.backends.claude_mem import (
    USER_AGENT,
    ClaudeMemError,
    derive_project_name,
    redact_text,
    redact_value,
)
from dynamiq.prompts import Message, MessageRole


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.health_payload: dict[str, Any] = {"status": "ok", "version": "17.18.1"}
        self.search_items: list[dict[str, Any]] = []
        self.semantic_items: list[dict[str, Any]] = []
        self.timeline_payload: dict[str, Any] = {"observations": []}
        self.batch_payload: Any = []
        self.save_payload: dict[str, Any] = {"success": True, "saved": True, "id": 101}
        self.force_status: dict[str, int] = {}
        self.force_redirect: str | None = None
        self.oversized_path: str | None = None
        self.truncate_path: str | None = None
        self.truncate_valid_json_path: str | None = None


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _make_handler(state: _MockWorkerState):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _record_and_dispatch(self, method: str) -> None:
            parsed = urlsplit(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b""
            body_json = None
            if raw_body:
                body_json = json.loads(raw_body.decode("utf-8"))

            state.requests.append(
                {
                    "method": method,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body_json,
                }
            )

            if state.force_redirect and parsed.path == state.force_redirect:
                port = self.server.server_address[1]
                self.send_response(302)
                self.send_header("Location", f"http://{self.server.server_address[0]}:{port}/api/health")
                self.end_headers()
                return

            if state.oversized_path and parsed.path == state.oversized_path:
                payload = json.dumps({"data": "x" * 4096}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if state.truncate_path and parsed.path == state.truncate_path:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "1024")
                self.end_headers()
                self.wfile.write(b'{"partial": true')
                return

            if state.truncate_valid_json_path and parsed.path == state.truncate_valid_json_path:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "50")
                self.end_headers()
                self.wfile.write(b"{}")
                return

            if parsed.path in state.force_status:
                status = state.force_status[parsed.path]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"status {status}"}).encode("utf-8"))
                return

            if parsed.path == "/api/health":
                payload = state.health_payload
            elif parsed.path == "/api/search":
                payload = {"observations": state.search_items}
            elif parsed.path == "/api/context/semantic":
                payload = {"results": state.semantic_items}
            elif parsed.path == "/api/timeline":
                payload = state.timeline_payload
            elif parsed.path == "/api/observations/batch":
                payload = state.batch_payload
            elif parsed.path == "/api/memory/save":
                payload = state.save_payload
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._record_and_dispatch("GET")

        def do_POST(self) -> None:
            self._record_and_dispatch("POST")

    return _Handler


@pytest.fixture
def mock_worker():
    state = _MockWorkerState()
    server = _ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()


def test_lazy_export_imports_claude_mem():
    import dynamiq.memory.backends as backends_pkg

    assert "ClaudeMem" in backends_pkg.__all__
    assert backends_pkg.ClaudeMem is ClaudeMem


def test_fail_closed_project_and_url_validation():
    with pytest.raises(ClaudeMemError, match="project"):
        ClaudeMem()
    with pytest.raises(ClaudeMemError, match="project"):
        ClaudeMem(project="   ")
    with pytest.raises(ClaudeMemError, match="CR, LF"):
        ClaudeMem(project="proj\r\ninjected")
    with pytest.raises(ClaudeMemError, match="CR, LF"):
        ClaudeMem(project="proj", auth_token="tok\nX-Evil: 1")
    with pytest.raises(ClaudeMemError, match="non-loopback"):
        ClaudeMem(project="proj", worker_url="https://example.com:37777")
    with pytest.raises(ClaudeMemError, match="non-loopback"):
        ClaudeMem(project="proj", worker_url="http://0.0.0.0:37777")
    with pytest.raises(ClaudeMemError, match="embedded credentials"):
        ClaudeMem(project="proj", worker_url="http://user:pass@127.0.0.1:37777")
    with pytest.raises(ClaudeMemError, match="http and https"):
        ClaudeMem(project="proj", worker_url="file:///etc/passwd")

    # Loopback variants + explicit allow_remote are accepted
    assert ClaudeMem(project="proj", worker_url="http://localhost:37777").project == "proj"
    assert ClaudeMem(project="proj", worker_url="http://[::1]:37777").project == "proj"
    assert ClaudeMem(project="proj", worker_url="https://remote.example:37777", allow_remote=True).allow_remote is True


def test_project_dir_disambiguation(tmp_path):
    dir_a = tmp_path / "one" / "app"
    dir_b = tmp_path / "two" / "app"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)

    proj_a = derive_project_name(dir_a)
    proj_b = derive_project_name(dir_b)
    assert proj_a.startswith("app-")
    assert proj_b.startswith("app-")
    assert proj_a != proj_b
    assert len(proj_a.split("-")[-1]) == 8

    backend = ClaudeMem(project_dir=str(dir_a))
    assert backend.project == proj_a


def test_health_never_sends_auth_and_non_health_sends_headers(mock_worker, monkeypatch, tmp_path):
    worker_url, state = mock_worker
    # Even if proxies or .netrc exist, they must not be used.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    netrc_path = tmp_path / ".netrc"
    netrc_path.write_text("machine 127.0.0.1 login netrcuser password netrcpass\n")
    monkeypatch.setenv("HOME", str(tmp_path))

    backend = ClaudeMem(worker_url=worker_url, project="proj-alpha", auth_token="secret-tok-1")
    health = backend.health()
    assert health["ok"] is True
    assert health["version"] == "17.18.1"

    state.search_items = [{"id": 1, "project": "proj-alpha", "text": "hello", "timestamp": 10.0}]
    results = backend.search_index(query="hello", obs_type="bugfix", search_type="observations")
    assert len(results) == 1

    health_req, search_req = state.requests
    assert health_req["headers"]["user-agent"] == USER_AGENT
    assert "x-claude-mem-token" not in health_req["headers"]
    assert "authorization" not in health_req["headers"]
    for forbidden in ("origin", "referer", "sec-fetch-mode", "sec-fetch-site"):
        assert forbidden not in health_req["headers"]
        assert forbidden not in search_req["headers"]

    assert search_req["headers"]["user-agent"] == USER_AGENT
    assert search_req["headers"]["x-claude-mem-token"] == "secret-tok-1"
    assert search_req["headers"]["authorization"] == "Bearer secret-tok-1"
    assert search_req["query"]["format"] == ["json"]
    assert search_req["query"]["obs_type"] == ["bugfix"]
    assert search_req["query"]["type"] == ["observations"]
    assert search_req["query"]["project"] == ["proj-alpha"]


def test_semantic_search_min_length_and_fallback(mock_worker):
    worker_url, state = mock_worker
    state.search_items = [{"id": 7, "project": "p1", "text": "short query hit", "created_at_epoch": 100}]
    state.semantic_items = [{"id": 8, "project": "p1", "text": "semantic hit", "created_at_epoch": 200}]

    backend = ClaudeMem(worker_url=worker_url, project="p1")

    # < 3 chars must NOT hit /api/context/semantic
    short_hits = backend.semantic_search("ab")
    assert len(short_hits) == 1
    assert short_hits[0]["id"] == 7
    assert [r["path"] for r in state.requests] == ["/api/search"]

    # Empty/whitespace does zero network calls
    state.requests.clear()
    assert backend.semantic_search("  ") == []
    assert state.requests == []

    # >= 3 chars hits /api/context/semantic
    sem_hits = backend.semantic_search("auth token")
    assert len(sem_hits) == 1
    assert sem_hits[0]["id"] == 8
    assert state.requests[0]["path"] == "/api/context/semantic"
    assert state.requests[0]["body"]["project"] == "p1"


def test_timeline_xor_is_error_and_user_prompt_heading_ignored(mock_worker):
    worker_url, state = mock_worker
    backend = ClaudeMem(worker_url=worker_url, project="p1")

    with pytest.raises(ClaudeMemError):
        backend.timeline()
    with pytest.raises(ClaudeMemError):
        backend.timeline(anchor=10, query="both")

    # isError: true must yield ok=False and empty IDs even when error text has "#999"
    state.timeline_payload = {
        "isError": True,
        "content": [{"type": "text", "text": "Observation #999 not found in timeline"}],
    }
    err_tl = backend.timeline(anchor=999)
    assert err_tl["ok"] is False
    assert err_tl["observation_ids"] == []

    # Markdown content must ignore "User Prompt #42" while extracting real observation IDs
    state.timeline_payload = {
        "content": [
            {
                "type": "text",
                "text": "## User Prompt #42\nInvestigated auth\n- #101 fixed token check\n- #102 added tests",
            }
        ]
    }
    ok_tl = backend.timeline(query="auth", depth_before=2, depth_after=3)
    assert ok_tl["ok"] is True
    assert ok_tl["observation_ids"] == [101, 102]
    assert 42 not in ok_tl["observation_ids"]


def test_batch_observations_count_access_false_and_shapes(mock_worker):
    worker_url, state = mock_worker
    backend = ClaudeMem(worker_url=worker_url, project="p1")

    # List response shape + project filtering
    state.batch_payload = [
        {"id": 1, "project": "p1", "text": "mine"},
        {"id": 2, "project": "other-project", "text": "foreign leak"},
    ]
    obs_list = backend.get_observations([1, 2])
    assert [o["id"] for o in obs_list] == [1]
    assert state.requests[-1]["body"]["countAccess"] is False

    # {"observations": [...]} shape
    state.batch_payload = {"observations": [{"id": 3, "project": "p1", "text": "wrapped"}]}
    obs_dict = backend.get_observations([3])
    assert [o["id"] for o in obs_dict] == [3]
    assert state.requests[-1]["body"]["countAccess"] is False


def test_pre_save_redaction_and_opt_in_save_behavior(mock_worker):
    worker_url, state = mock_worker

    # Default allow_save=False must NEVER call POST /api/memory/save
    readonly = ClaudeMem(worker_url=worker_url, project="p1")
    readonly.add(Message(role=MessageRole.USER, content="should not post"))
    skipped = readonly.save_memory("should not post")
    assert skipped["saved"] is False
    assert skipped["skipped"] is True
    assert state.requests == []

    # Opt-in allow_save=True scrubs <private> tags and secrets before POST
    writer = ClaudeMem(worker_url=worker_url, project="p1", allow_save=True)

    # Empty after redaction skips network call completely
    empty_res = writer.save_memory("<private>only secret</private>")
    assert empty_res["saved"] is False
    assert empty_res["skipped"] is True
    assert state.requests == []

    # Nested, stray closing, reconstructed opener, unclosed <private>, markdown-wrapped keys, PEM, Bearer
    raw_secret_text = (
        "Keep _sk-test1234567890_ and `ghp_abcd1234efgh5678` and github_pat_1234567890abcdef "
        "and AIzaSyTestKey1234567890 and AKIAIOSFODNN7EXAMPLE and xoxb-12345678-abcdef "
        "and bearer jwt.token.here "
        "and -----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA PRIVATE KEY----- "
        "<private>outer<private>inner</private>tail</private> "
        "</private>still_keep "
        "<pri</private>vate>RECONSTRUCTED_LEAK</private>"
    )
    meta = {
        "Authorization": "Bearer meta-secret-token",
        "key_sk-abc1234567890": "nested_gho_1234567890",
        "nested": ["<private>hidden</private>visible"],
    }
    res = writer.save_memory(raw_secret_text, title="Title sk-title1234567890", metadata=meta)
    assert res["ok"] is True
    assert res["saved"] is True
    assert len(state.requests) == 1

    posted = state.requests[0]["body"]
    assert "RECONSTRUCTED_LEAK" not in posted["text"]
    assert "outer" not in posted["text"]
    assert "inner" not in posted["text"]
    assert "sk-test1234567890" not in posted["text"]
    assert "ghp_abcd1234efgh5678" not in posted["text"]
    assert "github_pat_1234567890abcdef" not in posted["text"]
    assert "AIzaSyTestKey1234567890" not in posted["text"]
    assert "AKIAIOSFODNN7EXAMPLE" not in posted["text"]
    assert "xoxb-12345678-abcdef" not in posted["text"]
    assert "jwt.token.here" not in posted["text"]
    assert "MIIEowIBAAK" not in posted["text"]
    assert "still_keep" in posted["text"]
    assert "sk-title1234567890" not in posted["title"]
    assert "meta-secret-token" not in json.dumps(posted["metadata"])
    assert "sk-abc1234567890" not in json.dumps(posted["metadata"])
    assert "gho_1234567890" not in json.dumps(posted["metadata"])
    assert "hidden" not in json.dumps(posted["metadata"])
    assert "visible" in json.dumps(posted["metadata"])

    # Worker 2xx refusal (success: false / saved: false) must be detected
    state.save_payload = {"success": False, "error": "quota exceeded"}
    refused = writer.save_memory("valid memory text")
    assert refused["ok"] is False
    assert refused["saved"] is False


def test_private_redaction_linear_time_safety():
    adversarial = "<private> " * 5000 + "LEAK"
    start = time.monotonic()
    redacted = redact_text(adversarial)
    elapsed = time.monotonic() - start
    assert redacted == ""
    assert elapsed < 0.2

    assert redact_text("<private attr='1'>secret") == ""
    assert redact_text("A<pri<private>x</private>vate>SECRET</private>B") == "AB"
    assert redact_value({"sk-1234567890": ["_AIzaSyTestKey1234567890_"]}) == {
        "[REDACTED_SECRET]": ["_[REDACTED_SECRET]_"]
    }


def test_dynamiq_memory_interface_and_to_dict_secret_safety(mock_worker):
    worker_url, state = mock_worker
    state.search_items = [
        {"id": 10, "project": "p1", "created_at_epoch": 20.0},
        {"id": 11, "project": "p1", "created_at_epoch": 10.0},
        {"id": 12, "project": "other-proj", "text": "cross-project leak", "created_at_epoch": 30.0},
    ]
    state.batch_payload = {
        "observations": [
            {"id": 10, "project": "p1", "text": "second message", "role": "assistant", "created_at_epoch": 20.0},
            {"id": 11, "project": "p1", "text": "first message", "role": "user", "created_at_epoch": 10.0},
        ]
    }
    state.semantic_items = [
        {"id": 11, "project": "p1", "text": "first message", "role": "user", "created_at_epoch": 10.0}
    ]

    backend = ClaudeMem(worker_url=worker_url, project="p1", auth_token="top-secret")
    assert "auth_token" not in backend.to_dict()
    assert "auth_token" not in backend.to_dict(include_secure_params=True, for_tracing=True)
    assert backend.to_dict(include_secure_params=True, for_tracing=False)["auth_token"] == "top-secret"

    memory = Memory(backend=backend)
    all_msgs = memory.get_all()
    assert [m.content for m in all_msgs] == ["first message", "second message"]
    assert memory.is_empty() is False

    # Cross-project filter fails closed
    assert memory.search(query="first", filters={"project": "other-proj"}) == []
    found = memory.search(query="first")
    assert [m.content for m in found] == ["first message"]

    with pytest.raises(ClaudeMemError):
        backend.clear()


def test_offline_redirect_oversized_and_truncated_graceful_degradation(mock_worker):
    worker_url, state = mock_worker

    # 3xx redirect blocked
    state.force_redirect = "/api/health"
    backend = ClaudeMem(worker_url=worker_url, project="p1", max_response_bytes=512)
    assert backend.health()["ok"] is False

    # Oversized response blocked
    state.force_redirect = None
    state.oversized_path = "/api/search"
    assert backend.search_index(query="hello") == []

    # Truncated IncompleteRead handled gracefully (both invalid partial JSON and valid JSON shorter than Content-Length)
    state.oversized_path = None
    state.truncate_path = "/api/search"
    assert backend.search_index(query="hello") == []

    state.truncate_path = None
    state.truncate_valid_json_path = "/api/health"
    assert backend.health()["ok"] is False

    # Non-2xx status handled gracefully
    state.truncate_valid_json_path = None
    state.force_status["/api/health"] = 503
    assert backend.health()["ok"] is False

    # Unreachable port degrades gracefully
    offline = ClaudeMem(worker_url="http://127.0.0.1:9", project="p1", timeout=0.5)
    assert offline.health()["ok"] is False
    assert offline.get_all() == []
    assert offline.search(query="anything") == []
    assert offline.is_empty() is True


def test_recall_progressive_disclosure_and_fc_round_trip(mock_worker):
    worker_url, state = mock_worker
    state.semantic_items = [{"id": 21, "project": "p1", "title": "Auth decision"}]
    state.timeline_payload = {
        "content": [{"type": "text", "text": "User Prompt #5\n- #21 Auth decision\n- #22 Followup fix"}]
    }
    state.batch_payload = {
        "observations": [
            {"id": 21, "project": "p1", "text": "Use PKCE for OAuth"},
            {"id": 22, "project": "p1", "text": "Validate redirect URI"},
            {"id": 99, "project": "other-proj", "text": "Should be filtered"},
        ]
    }

    backend = ClaudeMem(worker_url=worker_url, project="p1", allow_save=True)
    recalled = backend.recall("OAuth PKCE", include_timeline=True)
    assert [obs["id"] for obs in recalled] == [21, 22]
    assert [r["path"] for r in state.requests] == [
        "/api/context/semantic",
        "/api/timeline",
        "/api/observations/batch",
    ]
    assert state.requests[2]["body"]["ids"] == [21, 22]
    assert state.requests[2]["body"]["countAccess"] is False

    # Memory wrapper function-calling round-trip
    state.requests.clear()
    tool_calls = [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}]
    memory = Memory(backend=backend)
    memory.add(role=MessageRole.ASSISTANT, content="Calling search", tool_calls=tool_calls)
    posted_meta = state.requests[0]["body"]["metadata"]
    assert "_tool_calls" in posted_meta

    state.search_items = [
        {
            "id": 31,
            "project": "p1",
            "text": "Calling search",
            "metadata": posted_meta,
            "created_at_epoch": 50.0,
        }
    ]
    [restored] = memory.get_all()
    assert restored.role == MessageRole.ASSISTANT
    assert restored.tool_calls == tool_calls
    assert "_tool_calls" not in restored.metadata
