"""Live E2B test of storing a file on disk in a sandbox (requires E2B_API_KEY).

Against a local envd instead: E2B_DEBUG=true, E2B_SANDBOX_URL=http://localhost:<port> and any E2B_API_KEY.
"""

import os
import threading
import uuid

import pytest

from dynamiq.connections import E2B as E2BConnection
from dynamiq.sandboxes.e2b import E2BSandbox


@pytest.fixture(scope="module")
def sandbox():
    if not os.getenv("E2B_API_KEY"):
        pytest.skip("E2B_API_KEY is not set; skipping live E2B test.")
    sandbox = E2BSandbox(connection=E2BConnection())
    sandbox.ensure_started()
    try:
        yield sandbox
    finally:
        sandbox.close(kill=True)


@pytest.mark.integration
def test_a_file_on_disk_replaces_a_fifo_at_its_destination(sandbox, tmp_path):
    folder = f"{sandbox.base_path}/fifo-{uuid.uuid4().hex[:8]}"
    destination = f"{folder}/orders.jsonl"
    # What a steered model runs with the shell tool before it names that file as a tool's output. The SDK gives a
    # streamed upload no timeout, and a write opens the FIFO and waits for a reader that never comes.
    assert sandbox.run_command_shell(f"mkdir -p {folder} && mkfifo {destination}").is_success
    data = os.urandom(3 * 1024 * 1024 + 17)
    local = tmp_path / "orders.jsonl"
    local.write_bytes(data)
    outcome = {}

    def store():
        with open(local, "rb") as content:  # what the agent hands the sandbox for a file on disk
            outcome["info"] = sandbox.store(destination, content, overwrite=True)

    upload = threading.Thread(target=store, daemon=True)
    upload.start()
    upload.join(30)

    assert not upload.is_alive(), "the upload is still waiting on the FIFO"
    assert (outcome["info"].path, outcome["info"].size) == (destination, len(data))
    landed = sandbox.run_command_shell(f"stat -c %F {destination} && ls -A {folder}")
    assert landed.stdout.splitlines() == ["regular file", "orders.jsonl"]
    assert sandbox.retrieve(destination) == data
