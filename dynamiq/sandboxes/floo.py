import os
import shlex
import threading
from typing import Any

from pydantic import ConfigDict, Field, PrivateAttr

from dynamiq.connections import Floo
from dynamiq.nodes import Node
from dynamiq.sandboxes.base import Sandbox, SandboxInfo, ShellCommandResult
from dynamiq.sandboxes.exceptions import SandboxConnectionError
from dynamiq.utils.logger import logger


class FlooSandbox(Sandbox):
    """Floo sandbox implementation.

    This implementation stores files in a Floo remote sandbox filesystem.
    A Floo sandbox's files live in a workspace, so reading and editing them
    needs no machine; a micro-VM attaches only while a command runs.
    Files persist for the lifetime of the sandbox session.

    Supports reconnecting to existing sandboxes by providing sandbox_id.

    Modeled on DaytonaSandbox/E2BSandbox. The underlying ``floo-sandbox``
    SDK (Modal-compatible ``Sandbox`` API) reads its key from the
    ``FLOO_API_KEY`` environment variable, so the connection's key
    (``FLOO_KEY`` in Dynamiq's env-var pattern) is bridged into it on use.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    connection: Floo
    base_path: str = Field(default="/home/user", description="Base path in the sandbox filesystem.")
    timeout: int = 3600

    app_name: str = Field(
        default="dynamiq",
        description="Name of the Floo app the sandbox is created on (created if missing).",
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Custom environment variables passed to the sandbox on creation.",
    )
    sandbox_id: str | None = Field(
        default=None,
        description="Existing sandbox ID to reconnect to. If None, a new sandbox is created.",
    )
    _sandbox: Any = PrivateAttr(default=None)
    _sandbox_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    @property
    def to_dict_exclude_params(self) -> dict[str, bool]:
        """Exclude sensitive fields from serialization."""
        return super().to_dict_exclude_params | {"envs": True}

    def to_dict(self, **kwargs) -> dict[str, Any]:
        """Convert the FlooSandbox instance to a dictionary."""
        for_tracing = kwargs.get("for_tracing", False)
        data = super().to_dict(**kwargs)
        if not for_tracing and self.envs is not None:
            data["envs"] = self.envs
        return data

    @property
    def current_sandbox_id(self) -> str | None:
        """Get the current sandbox ID (for saving/reconnecting later)."""
        return self.sandbox_id

    def _bridge_env(self) -> None:
        """Bridge the Dynamiq connection into the env vars the floo-sandbox SDK reads."""
        if self.connection.api_key:
            os.environ["FLOO_API_KEY"] = self.connection.api_key
        if self.connection.org_id:
            os.environ["FLOO_ORG_ID"] = self.connection.org_id

    def _ensure_sandbox(self):
        """Lazily initialize or reconnect to the Floo sandbox.

        Uses double-checked locking so concurrent threads never create duplicate sandboxes.
        """
        if self._sandbox is not None:
            return self._sandbox

        with self._sandbox_lock:
            if self._sandbox is not None:
                return self._sandbox

            self._bridge_env()
            # Local import: defer the optional floo-sandbox SDK (sandboxes extra) until a sandbox is used.
            import floo_sandbox

            if self.sandbox_id:
                try:
                    self._sandbox = floo_sandbox.Sandbox.from_id(self.sandbox_id)
                    logger.debug(f"Floo sandbox reconnected: {self.sandbox_id}")
                    self._ensure_directories()
                    return self._sandbox
                except Exception as e:
                    raise SandboxConnectionError(self.sandbox_id, cause=e, provider="Floo") from e

            try:
                app = floo_sandbox.App.lookup(self.app_name, create_if_missing=True)
                self._sandbox = floo_sandbox.Sandbox.create(
                    app=app,
                    timeout=self.timeout,
                    env=self.envs,
                )
            except Exception as e:
                raise SandboxConnectionError(self.sandbox_id, cause=e, provider="Floo") from e
            self.sandbox_id = self._sandbox.object_id
            logger.debug(f"Floo sandbox created: {self.sandbox_id}")
            self._ensure_directories()
            return self._sandbox

    def _ensure_directories(self) -> None:
        """Create the base directory inside the sandbox if it does not exist."""
        if self._sandbox is None:
            return
        try:
            self._sandbox.filesystem.make_directory(self.base_path)
            logger.debug(f"FlooSandbox ensured directory exists: {self.base_path}")
        except Exception as e:
            logger.warning(f"FlooSandbox failed to create directory: {e}")

    def run_command_shell(
        self,
        command: str,
        timeout: int = 60,
        run_in_background_enabled: bool = False,
    ) -> ShellCommandResult:
        """Execute a shell command in the Floo sandbox."""
        sandbox = self._ensure_sandbox()
        logger.debug(f"FlooSandbox running command: {command[:100]}...")

        try:
            if run_in_background_enabled:
                sandbox.exec("sh", "-c", f"nohup {command} > /dev/null 2>&1 &")
                return ShellCommandResult(background=True)

            process = sandbox.exec("sh", "-c", command, timeout=timeout)
            exit_code = process.wait()
            return ShellCommandResult(
                stdout=process.stdout.read(),
                stderr=process.stderr.read(),
                exit_code=exit_code,
            )
        except Exception as e:
            logger.error(f"Command execution failed: {e}")
            return ShellCommandResult(error=str(e))

    def upload_file(
        self,
        file_name: str,
        content: bytes,
        destination_path: str | None = None,
        ensure_parent_dirs: bool = True,
    ) -> str:
        """Upload a file to the Floo sandbox."""
        sandbox = self._ensure_sandbox()

        if destination_path is None:
            destination_path = f"{self.base_path}/{file_name}"

        if ensure_parent_dirs and destination_path:
            parent = destination_path.rsplit("/", 1)[0]
            if parent and parent != destination_path:
                try:
                    sandbox.filesystem.make_directory(parent)
                    logger.debug(f"FlooSandbox ensured parent dir: {parent}")
                except Exception as e:
                    logger.warning(f"FlooSandbox make_directory for {parent!r} failed (continuing): {e}")

        try:
            sandbox.filesystem.write_bytes(content, destination_path)
            logger.debug(f"FlooSandbox uploaded file: {destination_path}")
            return destination_path
        except Exception as e:
            logger.error(f"Failed to upload file {file_name}: {e}")
            raise

    def list_files(self, target_dir: str | None = None) -> list[str]:
        """List files in the Floo sandbox directory."""
        sandbox = self._ensure_sandbox()
        if target_dir is None:
            target_dir = self.base_path

        try:
            result: list[str] = []
            self._list_files_recursive(sandbox, target_dir, result)
            return result[: self.max_output_files]
        except Exception as e:
            logger.warning(f"FlooSandbox list_files failed for {target_dir}: {e}")
            return []

    def _list_files_recursive(self, sandbox, dir_path: str, result: list[str], depth: int = 0) -> None:
        """Recursively list files in a directory."""
        if depth > 3 or len(result) >= self.max_output_files:
            return
        for entry in sandbox.filesystem.list_files(dir_path):
            if str(getattr(entry, "type", "")).endswith("DIRECTORY"):
                self._list_files_recursive(sandbox, entry.path, result, depth + 1)
            else:
                result.append(entry.path)
            if len(result) >= self.max_output_files:
                return

    def exists(self, file_path: str) -> bool:
        """Return True when file exists in sandbox filesystem."""
        resolved_path = self._resolve_path(file_path)
        result = self.run_command_shell(f"test -e {shlex.quote(resolved_path)}")
        return result.is_success

    def retrieve(self, file_path: str) -> bytes:
        """Read file bytes from sandbox filesystem."""
        sandbox = self._ensure_sandbox()
        resolved_path = self._resolve_path(file_path)
        return sandbox.filesystem.read_bytes(resolved_path)

    def get_tools(self, llm: Any = None) -> list[Node]:
        """Return tools this sandbox provides for agent use."""
        from dynamiq.nodes.tools.file_tools import FileReadTool, FileWriteTool
        from dynamiq.nodes.tools.todo_tools import TodoWriteTool
        from dynamiq.sandboxes.tools.sandbox_info import SandboxInfoTool
        from dynamiq.sandboxes.tools.shell import SandboxShellTool

        tools = [
            SandboxShellTool(sandbox=self),
            FileWriteTool(file_store=self, absolute_file_paths_allowed=True),
            TodoWriteTool(file_store=self),
            SandboxInfoTool(sandbox=self),
        ]
        if llm is not None:
            tools.append(FileReadTool(file_store=self, llm=llm, absolute_file_paths_allowed=True))

        return tools

    def get_sandbox_info(self, port: int | None = None) -> SandboxInfo:
        """Return sandbox metadata including optional public URL for a port."""
        public_host: str | None = None
        public_url: str | None = None
        public_url_error: str | None = None
        if port is not None:
            try:
                sandbox = self._ensure_sandbox()
                tunnel = sandbox.tunnels().get(port)
                if tunnel is not None:
                    public_url = tunnel.url
                    public_host = tunnel.host
                else:
                    public_url_error = f"No Floo tunnel for port {port}; create the sandbox with that encrypted port."
            except Exception as e:
                logger.debug("tunnels failed: %s", e)
                public_url_error = str(e)
        return SandboxInfo(
            base_path=self.base_path,
            sandbox_id=self.sandbox_id,
            public_host=public_host,
            public_url=public_url,
            public_url_error=public_url_error,
        )

    def close(self, kill: bool = False) -> None:
        """Close the Floo sandbox connection.

        Args:
            kill: If False (default), just disconnects but keeps the sandbox alive
                  for reconnection. If True, terminates the sandbox.
        """
        if self._sandbox:
            try:
                if kill:
                    self._sandbox.terminate()
                    logger.debug(f"Floo sandbox terminated: {self.sandbox_id}")
                    self.sandbox_id = None
                else:
                    logger.debug(f"Floo sandbox disconnected (kept alive): {self.sandbox_id}")
            except Exception as e:
                logger.warning(f"FlooSandbox close() failed: {e}")
            finally:
                self._sandbox = None

    def __enter__(self):
        """Context manager entry."""
        self._ensure_sandbox()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __del__(self):
        """Destructor - attempt to close sandbox on garbage collection."""
        try:
            self.close()
        except Exception:
            ...
