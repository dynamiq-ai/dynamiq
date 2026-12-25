import hashlib
import http.client
import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, Field, PrivateAttr

from dynamiq.memory.backends.base import NAME_META_KEY, TOOL_CALL_ID_META_KEY, TOOL_CALLS_META_KEY, MemoryBackend
from dynamiq.prompts import Message, MessageRole
from dynamiq.utils.logger import logger

DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
USER_AGENT = "claude-mem-dynamiq/0.1.0"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB
ALLOWED_SEARCH_TYPES = frozenset({"observations", "sessions", "prompts", "all"})
_PRIVATE_TAG_TOKEN_RE = re.compile(r"<(/?)private(?=[>\s]|$)[^<>]*>", re.IGNORECASE)
_STRAY_CLOSE_PRIVATE_RE = re.compile(r"</private(?=[>\s]|$)[^<>]*>", re.IGNORECASE)
_UNCLOSED_PRIVATE_RE = re.compile(r"<private(?=[>\s]|$)[\s\S]*$", re.IGNORECASE)
_USER_PROMPT_HEADING_RE = re.compile(r"User\s+Prompt\s*#\d+", re.IGNORECASE)
_OBS_ID_HASH_RE = re.compile(r"(?<![A-Za-z0-9_])#(\d+)\b")

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
    re.IGNORECASE,
)
_BEARER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]+(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{7,}[A-Za-z0-9]"
    r"|gh[pousr]_[A-Za-z0-9_]{7,}[A-Za-z0-9]"
    r"|github_pat_[A-Za-z0-9_]{11,}[A-Za-z0-9]"
    r"|AIza[A-Za-z0-9_-]{15,}[A-Za-z0-9]"
    r"|AKIA[A-Z0-9]{12,}"
    r"|xox[bpas]-[A-Za-z0-9-]{7,}[A-Za-z0-9]"
    r")(?![A-Za-z0-9])"
)


class ClaudeMemError(Exception):
    """Error raised for invalid Claude-Mem configuration or unsupported operations."""


class _RedirectBlockedError(Exception):
    """Raised internally when the worker responds with an HTTP redirect."""

    def __init__(self, status_code: int, location: str = "") -> None:
        self.status_code = status_code
        self.location = location
        super().__init__(f"HTTP redirect blocked ({status_code})")


class _ResponseTooLargeError(Exception):
    """Raised internally when a worker response exceeds max_response_bytes."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP 3xx redirects instead of following them."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if fp is not None:
            try:
                fp.close()
            except OSError:
                pass
        raise _RedirectBlockedError(code, str(newurl or ""))

    def http_error_301(self, req, fp, code, msg, headers):
        return self.redirect_request(req, fp, code, msg, headers, headers.get("Location", ""))

    http_error_302 = http_error_301
    http_error_303 = http_error_301
    http_error_307 = http_error_301
    http_error_308 = http_error_301


def _validate_no_crlf(value: str, field_name: str) -> str:
    if "\r" in value or "\n" in value or "\x00" in value:
        raise ClaudeMemError(f"{field_name} must not contain CR, LF, or NUL characters.")
    return value


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.strip().lower().rstrip(".")
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if getattr(ip, "ipv4_mapped", None) is not None:
        return ip.ipv4_mapped.is_loopback
    return False


def validate_worker_url(worker_url: str, *, allow_remote: bool = False) -> str:
    """Validate worker_url scheme, absence of embedded credentials, and loopback restriction."""
    if not isinstance(worker_url, str) or not worker_url.strip():
        raise ClaudeMemError("worker_url must be a non-empty URL.")
    cleaned = _validate_no_crlf(worker_url.strip(), "worker_url")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ClaudeMemError(f"Unsupported worker_url scheme '{parsed.scheme}'; only http and https are allowed.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ClaudeMemError("worker_url must not contain embedded credentials.")
    if parsed.query or parsed.fragment:
        raise ClaudeMemError("worker_url must not contain a query string or fragment.")
    hostname = parsed.hostname
    if not hostname:
        raise ClaudeMemError("worker_url must include a hostname.")
    if not allow_remote and not _is_loopback_host(hostname):
        raise ClaudeMemError(
            f"Refusing non-loopback worker_url host '{hostname}'. Set allow_remote=True to allow remote hosts."
        )
    return cleaned.rstrip("/")


def derive_project_name(directory: str | Path) -> str:
    """Derive a collision-resistant project identifier from a directory path."""
    if not directory or (isinstance(directory, str) and not directory.strip()):
        raise ClaudeMemError("project_dir must not be empty.")
    resolved = str(Path(directory).expanduser().resolve())
    base = Path(resolved).name or "workspace"
    base_clean = re.sub(r"[\r\n\x00]+", "", base).strip() or "workspace"
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:8]
    return f"{base_clean}-{digest}"


def _strip_matched_private_spans(text: str) -> tuple[str, bool]:
    """Strip matched <private>...</private> blocks in a single linear O(N) scan."""
    stack: list[int] = []
    spans: list[tuple[int, int]] = []
    for match in _PRIVATE_TAG_TOKEN_RE.finditer(text):
        is_closing = match.group(1) == "/"
        if not is_closing:
            stack.append(match.start())
        elif stack:
            open_start = stack.pop()
            if not stack:
                spans.append((open_start, match.end()))
    if not spans:
        return text, False
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), True


def scrub_private_tags(text: str) -> str:
    """Strip nested, stray, and unclosed <private> tags in linear time to a fixed point."""
    if not text:
        return ""
    current = text
    # Every pass that makes progress removes at least one tag, guaranteeing termination.
    while True:
        stripped, changed = _strip_matched_private_spans(current)
        if changed:
            current = stripped
            continue
        without_stray = _STRAY_CLOSE_PRIVATE_RE.sub("", current)
        if without_stray != current:
            current = without_stray
            continue
        without_unclosed = _UNCLOSED_PRIVATE_RE.sub("", current)
        if without_unclosed != current:
            current = without_unclosed
            continue
        break
    return current


def scrub_secrets(text: str) -> str:
    """Scrub PEM private keys, Bearer tokens, and common API key patterns."""
    if not text:
        return ""
    result = _PEM_PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    result = _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", result)
    result = _API_KEY_RE.sub("[REDACTED_SECRET]", result)
    return result


def redact_text(text: str) -> str:
    """Strip <private> blocks and scrub secrets from a string."""
    return scrub_secrets(scrub_private_tags(text))


def redact_value(value: Any) -> Any:
    """Recursively redact strings, dicts (keys and values), lists, and tuples."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {(redact_text(k) if isinstance(k, str) else k): redact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def _coerce_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        numeric = float(value)
        # Heuristic: epoch milliseconds vs epoch seconds
        if numeric > 1e12:
            return numeric / 1000.0
        return numeric
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return 0.0
        try:
            dt = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError:
            pass
        try:
            return _coerce_timestamp(float(stripped))
        except ValueError:
            return 0.0
    return 0.0


def _parse_observation_ids_from_text(text: str) -> list[int]:
    """Parse observation IDs from timeline markdown/text while ignoring User Prompt headings."""
    cleaned = _USER_PROMPT_HEADING_RE.sub("", text)
    seen: set[int] = set()
    ids: list[int] = []
    for match in _OBS_ID_HASH_RE.finditer(cleaned):
        obs_id = int(match.group(1))
        if obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


class ClaudeMem(MemoryBackend):
    """Opt-in MemoryBackend backed by a local Claude-Mem (:37777) HTTP worker."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "ClaudeMem"
    worker_url: str = Field(default=DEFAULT_WORKER_URL, description="Base URL of the Claude-Mem HTTP worker.")
    project: str | None = Field(default=None, description="Project isolation identifier.")
    project_dir: str | None = Field(
        default=None,
        description="Optional directory used to derive a path-hashed project identifier when project is omitted.",
    )
    auth_token: str | None = Field(default=None, description="Optional worker bearer/token credential.")
    allow_remote: bool = Field(
        default=False,
        description="Allow non-loopback worker URLs. Keep False unless connecting to an explicit remote worker.",
    )
    allow_save: bool = Field(
        default=False,
        description="Enable writes via POST /api/memory/save. Disabled by default for opt-in safety.",
    )
    timeout: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0, description="HTTP request timeout in seconds.")
    max_response_bytes: int = Field(
        default=DEFAULT_MAX_RESPONSE_BYTES,
        gt=0,
        description="Maximum HTTP response body size in bytes.",
    )
    default_limit: int = Field(default=20, gt=0, description="Default maximum number of items returned.")

    _resolved_url: str = PrivateAttr(default="")
    _resolved_project: str = PrivateAttr(default="")

    def model_post_init(self, __context: Any) -> None:
        """Validate configuration locally without making unsolicited network calls."""
        self._resolved_url = validate_worker_url(self.worker_url, allow_remote=self.allow_remote)

        if self.project is not None:
            stripped_project = self.project.strip()
            if not stripped_project:
                raise ClaudeMemError("project must not be empty or whitespace-only.")
            self._resolved_project = _validate_no_crlf(stripped_project, "project")
            self.project = self._resolved_project
        elif self.project_dir is not None:
            derived = derive_project_name(self.project_dir)
            self._resolved_project = _validate_no_crlf(derived, "project")
            self.project = self._resolved_project
        else:
            raise ClaudeMemError("project (or project_dir) is required for strict project isolation.")

        if self.auth_token is not None:
            _validate_no_crlf(self.auth_token, "auth_token")

    @property
    def to_dict_exclude_params(self) -> dict[str, bool]:
        """Exclude runtime-only or sensitive fields by default."""
        return super().to_dict_exclude_params | {"auth_token": True}  # nosec B105

    def to_dict(self, include_secure_params: bool = False, for_tracing: bool = False, **kwargs: Any) -> dict[str, Any]:
        """Serialize configuration while keeping auth_token out of tracing and default dumps."""
        kwargs.pop("include_secure_params", None)
        kwargs.pop("for_tracing", None)
        exclude = set(kwargs.pop("exclude", self.to_dict_exclude_params))
        if include_secure_params and not for_tracing:
            exclude.discard("auth_token")
        else:
            exclude.add("auth_token")
        return super().to_dict(exclude=exclude, **kwargs)

    def _effective_project(self, project: str | None = None) -> str:
        target = self._resolved_project if project is None else project.strip()
        if not target:
            raise ClaudeMemError("project must not be empty or whitespace-only.")
        return _validate_no_crlf(target, "project")

    def _build_headers(self, *, include_auth: bool, has_body: bool) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if include_auth and self.auth_token and self.auth_token.strip():
            token = _validate_no_crlf(self.auth_token.strip(), "auth_token")
            headers["X-Claude-Mem-Token"] = token
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        include_auth: bool = True,
    ) -> dict[str, Any]:
        base_url = validate_worker_url(self._resolved_url or self.worker_url, allow_remote=self.allow_remote)
        url = f"{base_url}{path}"
        if params:
            filtered_params = [(k, str(v)) for k, v in params.items() if v is not None]
            if filtered_params:
                url = f"{url}?{urllib.parse.urlencode(filtered_params)}"

        body_bytes: bytes | None = None
        if json_body is not None:
            body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")

        headers = self._build_headers(include_auth=include_auth, has_body=body_bytes is not None)
        request = urllib.request.Request(url=url, data=body_bytes, headers=headers, method=method)
        # ProxyHandler({}) disables environment/OS proxies; _NoRedirectHandler rejects 3xx redirects.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())

        try:
            with opener.open(request, timeout=self.timeout) as response:  # nosec B310
                status_code = getattr(response, "status", 200)
                raw_content_length = response.headers.get("Content-Length") if response.headers else None
                expected_length: int | None = None
                if raw_content_length is not None:
                    try:
                        expected_length = int(raw_content_length.strip())
                    except ValueError as exc:
                        raise http.client.HTTPException(
                            f"Invalid Content-Length header: {raw_content_length!r}"
                        ) from exc
                    if expected_length < 0:
                        raise http.client.HTTPException(f"Negative Content-Length header: {expected_length}")
                    if expected_length > self.max_response_bytes:
                        raise _ResponseTooLargeError(
                            f"Worker response Content-Length {expected_length} exceeded {self.max_response_bytes} bytes"
                        )
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = response.read(min(65536, self.max_response_bytes - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > self.max_response_bytes:
                        raise _ResponseTooLargeError(f"Worker response exceeded {self.max_response_bytes} bytes")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                if expected_length is not None and len(raw) < expected_length:
                    raise http.client.IncompleteRead(raw, expected_length - len(raw))
        except _RedirectBlockedError as exc:
            logger.debug("Claude-Mem blocked redirect from %s: %s", path, exc)
            return {"ok": False, "status": "redirect_blocked", "status_code": exc.status_code, "error": str(exc)}
        except _ResponseTooLargeError as exc:
            logger.warning("Claude-Mem response too large on %s: %s", path, exc)
            return {"ok": False, "status": "response_too_large", "error": str(exc)}
        except urllib.error.HTTPError as exc:
            status_code = exc.code
            try:
                exc.close()
            except OSError:
                pass
            logger.debug("Claude-Mem HTTP %s on %s", status_code, path)
            return {"ok": False, "status": "http_error", "status_code": status_code, "error": f"HTTP {status_code}"}
        except (
            urllib.error.URLError,
            http.client.IncompleteRead,
            http.client.HTTPException,
            OSError,
            TimeoutError,
        ) as exc:
            logger.debug("Claude-Mem worker unavailable on %s: %s", path, exc)
            return {"ok": False, "status": "offline", "error": str(exc)}

        if status_code >= 300:
            return {"ok": False, "status": "http_error", "status_code": status_code, "error": f"HTTP {status_code}"}

        if not raw:
            return {"ok": True, "data": {}}

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.debug("Claude-Mem invalid JSON from %s: %s", path, exc)
            return {"ok": False, "status": "invalid_json", "error": str(exc)}

        return {"ok": True, "status_code": status_code, "data": decoded}

    def _filter_items_by_project(self, items: list[Any], project: str) -> list[dict[str, Any]]:
        filtered: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            item_project = item.get("project")
            if item_project is None:
                meta = item.get("metadata")
                if isinstance(meta, dict):
                    item_project = meta.get("project")
            if isinstance(item_project, str) and item_project.strip() and item_project.strip() != project:
                continue
            filtered.append(item)
        return filtered

    def _extract_items(self, payload: Any, project: str) -> list[dict[str, Any]]:
        candidates: list[Any] = []
        if isinstance(payload, list):
            candidates = payload
        elif isinstance(payload, dict):
            for key in ("observations", "results", "items", "data", "sessions", "prompts"):
                val = payload.get(key)
                if isinstance(val, list):
                    candidates.extend(val)
        return self._filter_items_by_project(candidates, project)

    def health(self) -> dict[str, Any]:
        """Check worker health via GET /api/health without sending auth headers."""
        res = self._request_json("GET", "/api/health", include_auth=False)
        if not res.get("ok"):
            return {
                "ok": False,
                "status": res.get("status", "offline"),
                "error": res.get("error", "offline"),
            }
        data = res.get("data")
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "status": "ok"}

    def search_index(
        self,
        query: str | None = None,
        *,
        obs_type: str | None = None,
        search_type: str | None = None,
        limit: int | None = None,
        project: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query GET /api/search?format=json with strict project isolation."""
        effective_project = self._effective_project(project)
        params: dict[str, Any] = {
            "format": "json",
            "project": effective_project,
            "limit": limit if limit is not None else self.default_limit,
        }
        if query is not None and query.strip():
            params["query"] = query.strip()
        if obs_type is not None and str(obs_type).strip():
            params["obs_type"] = str(obs_type).strip()
        if search_type is not None and str(search_type).strip():
            normalized_type = str(search_type).strip().lower()
            if normalized_type not in ALLOWED_SEARCH_TYPES:
                raise ClaudeMemError(
                    f"Unsupported search type '{search_type}'. Expected one of {sorted(ALLOWED_SEARCH_TYPES)}."
                )
            params["type"] = normalized_type

        res = self._request_json("GET", "/api/search", params=params, include_auth=True)
        if not res.get("ok"):
            return []
        return self._extract_items(res.get("data"), effective_project)

    def semantic_search(
        self,
        query: str,
        *,
        obs_type: str | None = None,
        limit: int | None = None,
        project: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query POST /api/context/semantic when len(query.strip()) >= 3, else fall back cleanly."""
        effective_project = self._effective_project(project)
        cleaned = (query or "").strip()
        if len(cleaned) < 3:
            if not cleaned:
                return []
            return self.search_index(query=cleaned, obs_type=obs_type, limit=limit, project=effective_project)

        body: dict[str, Any] = {
            "query": cleaned,
            "project": effective_project,
            "limit": limit if limit is not None else self.default_limit,
        }
        if obs_type is not None and str(obs_type).strip():
            body["obs_type"] = str(obs_type).strip()

        res = self._request_json("POST", "/api/context/semantic", json_body=body, include_auth=True)
        if not res.get("ok"):
            return self.search_index(query=cleaned, obs_type=obs_type, limit=limit, project=effective_project)

        items = self._extract_items(res.get("data"), effective_project)
        if not items:
            return self.search_index(query=cleaned, obs_type=obs_type, limit=limit, project=effective_project)
        return items

    def timeline(
        self,
        *,
        anchor: int | str | None = None,
        query: str | None = None,
        depth_before: int | None = None,
        depth_after: int | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Query GET /api/timeline enforcing anchor XOR query and safe error handling."""
        effective_project = self._effective_project(project)
        has_anchor = anchor is not None and str(anchor).strip() != ""
        has_query = query is not None and query.strip() != ""
        if has_anchor == has_query:
            raise ClaudeMemError("timeline requires exactly one of 'anchor' or 'query' (mutually exclusive).")

        params: dict[str, Any] = {"project": effective_project}
        if has_anchor:
            params["anchor"] = str(anchor).strip()
        else:
            params["query"] = query.strip()  # type: ignore[union-attr]
        if depth_before is not None:
            params["depth_before"] = depth_before
        if depth_after is not None:
            params["depth_after"] = depth_after

        res = self._request_json("GET", "/api/timeline", params=params, include_auth=True)
        if not res.get("ok"):
            return {
                "ok": False,
                "observation_ids": [],
                "observations": [],
                "error": res.get("error", "offline"),
            }

        data = res.get("data")
        if isinstance(data, dict) and data.get("isError") is True:
            error_msg = "Timeline returned an error response."
            content = data.get("content")
            if isinstance(content, list):
                texts = [str(b.get("text")) for b in content if isinstance(b, dict) and b.get("text")]
                if texts:
                    error_msg = "\n".join(texts)
            return {
                "ok": False,
                "observation_ids": [],
                "observations": [],
                "error": error_msg,
                "raw": data,
            }

        observations = self._extract_items(data, effective_project)
        obs_ids: list[int | str] = []
        seen: set[int | str] = set()
        for item in observations:
            item_id = item.get("id")
            if item_id is not None and item_id not in seen:
                seen.add(item_id)
                obs_ids.append(item_id)

        if not obs_ids and isinstance(data, dict):
            if isinstance(data.get("ids"), list):
                for raw_id in data["ids"]:
                    if raw_id is not None and raw_id not in seen:
                        seen.add(raw_id)
                        obs_ids.append(raw_id)
            elif isinstance(data.get("content"), list):
                text_chunks = [
                    str(block.get("text")) for block in data["content"] if isinstance(block, dict) and block.get("text")
                ]
                for parsed_id in _parse_observation_ids_from_text("\n".join(text_chunks)):
                    if parsed_id not in seen:
                        seen.add(parsed_id)
                        obs_ids.append(parsed_id)

        return {
            "ok": True,
            "observation_ids": obs_ids,
            "observations": observations,
            "raw": data,
        }

    def get_observations(self, ids: list[int | str], *, project: str | None = None) -> list[dict[str, Any]]:
        """Hydrate full observation records via POST /api/observations/batch with countAccess=false."""
        effective_project = self._effective_project(project)
        if not ids:
            return []

        deduped_ids: list[int | str] = []
        seen: set[int | str] = set()
        for item_id in ids:
            if item_id is not None and item_id not in seen:
                seen.add(item_id)
                deduped_ids.append(item_id)
        if not deduped_ids:
            return []

        body = {
            "ids": deduped_ids,
            "countAccess": False,
            "project": effective_project,
        }
        res = self._request_json("POST", "/api/observations/batch", json_body=body, include_auth=True)
        if not res.get("ok"):
            return []

        data = res.get("data")
        if isinstance(data, list):
            return self._filter_items_by_project(data, effective_project)
        if isinstance(data, dict) and isinstance(data.get("observations"), list):
            return self._filter_items_by_project(data["observations"], effective_project)
        return self._extract_items(data, effective_project)

    def recall(
        self,
        query: str,
        *,
        obs_type: str | None = None,
        search_type: str | None = None,
        limit: int | None = None,
        include_timeline: bool = False,
        project: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run 3-step progressive disclosure: search -> optional timeline -> batch hydration."""
        effective_project = self._effective_project(project)
        cleaned = (query or "").strip()
        if len(cleaned) >= 3 and search_type is None:
            hits = self.semantic_search(cleaned, obs_type=obs_type, limit=limit, project=effective_project)
        else:
            hits = self.search_index(
                query=cleaned or None,
                obs_type=obs_type,
                search_type=search_type,
                limit=limit,
                project=effective_project,
            )
        if not hits:
            return []

        ids: list[int | str] = []
        seen: set[int | str] = set()
        for hit in hits:
            hit_id = hit.get("id")
            if hit_id is not None and hit_id not in seen:
                seen.add(hit_id)
                ids.append(hit_id)

        if include_timeline and ids:
            tl = self.timeline(anchor=ids[0], project=effective_project)
            if tl.get("ok"):
                for tl_id in tl.get("observation_ids", []):
                    if tl_id not in seen:
                        seen.add(tl_id)
                        ids.append(tl_id)

        if ids:
            hydrated = self.get_observations(ids, project=effective_project)
            if hydrated:
                if limit is not None and limit > 0:
                    return hydrated[:limit]
                return hydrated

        if limit is not None and limit > 0:
            return hits[:limit]
        return hits

    def save_memory(
        self,
        text: str,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly save a memory item via POST /api/memory/save when allow_save=True."""
        effective_project = self._effective_project(project)
        if not self.allow_save:
            return {"ok": False, "saved": False, "skipped": True, "reason": "save_disabled"}

        redacted_text = redact_text(text or "")
        if not redacted_text.strip():
            return {"ok": False, "saved": False, "skipped": True, "reason": "empty_after_redaction"}

        body: dict[str, Any] = {
            "text": redacted_text,
            "project": effective_project,
        }
        if title is not None:
            redacted_title = redact_text(title)
            if redacted_title.strip():
                body["title"] = redacted_title
        if metadata:
            body["metadata"] = redact_value(metadata)

        res = self._request_json("POST", "/api/memory/save", json_body=body, include_auth=True)
        if not res.get("ok"):
            return {
                "ok": False,
                "saved": False,
                "status": res.get("status", "offline"),
                "error": res.get("error", "offline"),
            }

        data = res.get("data")
        if isinstance(data, dict):
            if data.get("success") is False or data.get("saved") is False:
                return {
                    "ok": False,
                    "saved": False,
                    "error": data.get("error") or data.get("message") or "Worker refused memory save.",
                    "raw": data,
                }
            return {"ok": True, "saved": True, "raw": data}

        return {"ok": True, "saved": True, "raw": data}

    def _hydrate_if_needed(self, items: list[dict[str, Any]], project: str) -> list[dict[str, Any]]:
        if not items:
            return []
        ids_to_fetch: list[int | str] = []
        seen: set[int | str] = set()
        for item in items:
            item_id = item.get("id")
            has_body = any(
                isinstance(item.get(field), str) and item.get(field, "").strip()
                for field in ("text", "content", "narrative")
            )
            if item_id is not None and not has_body and item_id not in seen:
                seen.add(item_id)
                ids_to_fetch.append(item_id)

        if not ids_to_fetch:
            return items

        hydrated = self.get_observations(ids_to_fetch, project=project)
        if not hydrated:
            return items
        by_id = {obs.get("id"): obs for obs in hydrated if obs.get("id") is not None}
        merged: list[dict[str, Any]] = []
        for item in items:
            item_id = item.get("id")
            merged.append(by_id.get(item_id, item))
        return merged

    def _item_to_message(self, item: dict[str, Any]) -> Message:
        raw_meta = item.get("metadata")
        metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}

        for key in ("id", "project", "type", "obs_type", "title", "subtitle"):
            if item.get(key) is not None and key not in metadata:
                metadata[key] = item[key]

        if "timestamp" not in metadata:
            ts = item.get("created_at_epoch") or item.get("timestamp") or item.get("created_at")
            if ts is not None:
                metadata["timestamp"] = _coerce_timestamp(ts)
            else:
                metadata["timestamp"] = 0.0

        role_raw = metadata.get("role") or item.get("role") or MessageRole.USER.value
        try:
            role = MessageRole(role_raw)
        except ValueError:
            role = MessageRole.USER

        content = ""
        for field in ("text", "content", "narrative"):
            val = item.get(field)
            if isinstance(val, str) and val:
                content = val
                break
        if not content:
            parts = [str(item[k]) for k in ("title", "subtitle") if isinstance(item.get(k), str) and item.get(k)]
            content = "\n".join(parts)

        return Message(
            role=role,
            content=content,
            metadata=metadata,
        )

    def _matches_filters(self, message: Message, filters: dict[str, Any]) -> bool:
        if not filters:
            return True
        meta = message.metadata or {}
        for key, expected in filters.items():
            actual = meta.get(key)
            if isinstance(expected, list):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    def add(self, message: Message) -> None:
        """Persist a Dynamiq Message via POST /api/memory/save only when allow_save=True."""
        if not self.allow_save:
            logger.debug("ClaudeMem.add skipped because allow_save=False (opt-in write policy).")
            return

        metadata = dict(message.metadata or {})
        metadata.setdefault("role", message.role.value if isinstance(message.role, MessageRole) else str(message.role))
        if message.tool_calls is not None and TOOL_CALLS_META_KEY not in metadata:
            metadata[TOOL_CALLS_META_KEY] = json.dumps(message.tool_calls)
        if message.tool_call_id is not None and TOOL_CALL_ID_META_KEY not in metadata:
            metadata[TOOL_CALL_ID_META_KEY] = message.tool_call_id
        if message.name is not None and NAME_META_KEY not in metadata:
            metadata[NAME_META_KEY] = message.name

        title_raw = metadata.get("title")
        title = str(title_raw) if isinstance(title_raw, str) else None

        content = message.content if isinstance(message.content, str) else str(message.content or "")
        result = self.save_memory(content, title=title, metadata=metadata)
        if not result.get("ok") and not result.get("skipped"):
            logger.warning("ClaudeMem.add failed gracefully: %s", result.get("error", "unknown error"))

    def get_all(self, limit: int | None = None) -> list[Message]:
        """Retrieve messages for the isolated project sorted oldest-first."""
        effective_project = self._effective_project()
        fetch_limit = limit if (limit is not None and limit > 0) else self.default_limit
        items = self.search_index(query=None, limit=fetch_limit, project=effective_project)
        hydrated = self._hydrate_if_needed(items, effective_project)
        messages = [self._item_to_message(item) for item in hydrated]
        messages.sort(key=lambda msg: _coerce_timestamp((msg.metadata or {}).get("timestamp")))
        if limit is not None and limit > 0 and len(messages) > limit:
            return messages[-limit:]
        return messages

    def search(
        self,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[Message]:
        """Search Claude-Mem observations using semantic context or search index."""
        effective_project = self._effective_project()
        remaining_filters = dict(filters or {})
        requested_project = remaining_filters.pop("project", None)
        if requested_project is not None and str(requested_project).strip() != effective_project:
            return []

        obs_type = remaining_filters.pop("obs_type", None)
        search_type = remaining_filters.pop("type", None)

        effective_limit = limit if (limit is not None and limit > 0) else self.default_limit
        cleaned_query = (query or "").strip()

        if cleaned_query and len(cleaned_query) >= 3 and search_type is None:
            items = self.semantic_search(
                cleaned_query,
                obs_type=obs_type,
                limit=effective_limit,
                project=effective_project,
            )
        else:
            items = self.search_index(
                query=cleaned_query or None,
                obs_type=obs_type,
                search_type=search_type,
                limit=effective_limit,
                project=effective_project,
            )

        hydrated = self._hydrate_if_needed(items, effective_project)
        messages = [self._item_to_message(item) for item in hydrated]
        if remaining_filters:
            messages = [msg for msg in messages if self._matches_filters(msg, remaining_filters)]
        if limit is not None and limit > 0 and len(messages) > limit:
            return messages[:limit]
        return messages

    def is_empty(self) -> bool:
        """Check whether any memory items are stored for this project."""
        return len(self.get_all(limit=1)) == 0

    def clear(self) -> None:
        """Claude-Mem worker does not expose a bulk wipe endpoint."""
        raise ClaudeMemError("Clearing memories is not supported by the Claude-Mem worker API.")
