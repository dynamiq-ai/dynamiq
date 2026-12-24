class SandboxConnectionError(Exception):
    """Raised when connecting to an existing sandbox fails after retries."""

    def __init__(self, sandbox_id: str, cause: Exception | None = None, provider: str = "E2B"):
        self.sandbox_id = sandbox_id
        self.cause = cause
        super().__init__(
            f"Failed to connect to {provider} sandbox {sandbox_id}. "
            "The sandbox may have been killed or expired." + (f" Cause: {cause}" if cause else "")
        )


class SandboxFileCollectionError(FileNotFoundError):
    """Raised when some requested files could not be downloaded from a sandbox.

    ``files`` holds the ones that were downloaded and ``failed_paths`` the ones that were not.
    """

    def __init__(self, files: list, failures: dict[str, Exception]):
        self.files = files
        self.failed_paths = list(failures)
        details = "; ".join(f"'{path}': {error}" for path, error in failures.items())
        super().__init__(f"Failed to download requested file(s) {details}")
