import json
import logging
from io import BytesIO

import httpx
import pytest
from llama_cloud import LlamaCloud as LlamaCloudClient

from dynamiq.components.converters.base import FileSkippedError
from dynamiq.components.converters.llama_parse import LlamaParseError, LlamaParseFileConverter
from dynamiq.connections import LlamaCloud
from dynamiq.types import DocumentCreationMode
from dynamiq.types.cancellation import CanceledException

API_KEY = "llx-secret-key"
URL = "https://llama.test"
FILES_PATH = "/api/v1/beta/files"
JOBS_PATH = "/api/v2/parse"


def markdown_page(number, content):
    return {"page_number": number, "markdown": content, "success": True}


class FakeLlamaCloud:
    """The LlamaCloud endpoints the converter uses, behind the real SDK client.

    `failures` maps a "METHOD path" to the status and body returned instead of the normal response.
    """

    def __init__(self, statuses=("COMPLETED",), result=None, failures=None, error_message=None):
        self.statuses = list(statuses)
        self.result = result if result is not None else {"markdown": {"pages": [markdown_page(1, "# Title")]}}
        self.failures = failures or {}
        self.error_message = error_message
        self.calls = []
        self.uploads = []
        self.job_requests = []
        self.expands = []
        self.client = LlamaCloudClient(
            api_key=API_KEY,
            base_url=URL,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.handle)),
        )

    def handle(self, request):
        call = f"{request.method} {request.url.path}"
        self.calls.append(call)
        if call in self.failures:
            status, body = self.failures[call]
            return httpx.Response(status, json=body)

        if call == f"POST {FILES_PATH}":
            self.uploads.append(request.read())
            number = len(self.uploads)
            return httpx.Response(200, json={"id": f"file-{number}", "name": "file", "project_id": "p"})
        if call == f"POST {JOBS_PATH}":
            self.job_requests.append(json.loads(request.read()))
            return httpx.Response(200, json=self.job("PENDING"))
        if request.method == "GET":
            expand = request.url.params.get_list("expand") or request.url.params.get_list("expand[]")
            if expand:
                self.expands.append(expand)
                return httpx.Response(200, json={"job": self.job("COMPLETED"), **self.result})
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return httpx.Response(200, json={"job": self.job(status)})
        if call.endswith("/cancel"):
            return httpx.Response(200, json=self.job("CANCELLED"))
        if request.method == "DELETE" and request.url.path.startswith(JOBS_PATH):
            return httpx.Response(200, json={"id": "job-1", "project_id": "p"})
        return httpx.Response(204)

    def job(self, status):
        return {"id": "job-1", "project_id": "p", "status": status, "error_message": self.error_message}

    @property
    def cleanup_calls(self):
        return [call for call in self.calls if call.startswith("DELETE") or call.endswith("/cancel")]


CANCEL_JOB = f"POST {JOBS_PATH}/job-1/cancel"
DELETE_JOB = f"DELETE {JOBS_PATH}/job-1"
DELETE_FILE = f"DELETE {FILES_PATH}/file-1"


def make_converter(service, **overrides):
    params = {"poll_interval_seconds": 0.001, **overrides}
    return LlamaParseFileConverter(connection=LlamaCloud(api_key=API_KEY, url=URL), client=service.client, **params)


def make_file(name="report.pdf", content=b"%PDF-content"):
    file = BytesIO(content)
    file.name = name
    return file


def test_file_is_uploaded_parsed_and_deleted():
    service = FakeLlamaCloud(statuses=["PENDING", "RUNNING", "COMPLETED"])

    documents = make_converter(service).run(files=[make_file("dir/report.pdf")], metadata={"team": "a"})["documents"]

    assert [document.content for document in documents] == ["# Title"]
    assert documents[0].metadata == {
        "team": "a",
        "file_path": "dir/report.pdf",
        "llama_parse_job_id": "job-1",
        "llama_parse_tier": "cost_effective",
        "llama_parse_version": "latest",
        "llama_parse_pages": 1,
    }
    assert b'filename="report.pdf"' in service.uploads[0]
    assert b"%PDF-content" in service.uploads[0]
    assert service.job_requests == [
        {
            "file_id": "file-1",
            "tier": "cost_effective",
            "version": "latest",
            "disable_cache": True,
            "processing_control": {"job_failure_conditions": {"allowed_page_failure_ratio": 0.00001}},
        }
    ]
    assert service.cleanup_calls == [DELETE_JOB, DELETE_FILE]


def test_settings_are_sent_to_the_service():
    service = FakeLlamaCloud()

    make_converter(service, tier="agentic", version="2026-12-01", cache_enabled=True).run(files=[make_file()])

    request = service.job_requests[0]
    assert (request["tier"], request["version"], request["disable_cache"]) == ("agentic", "2026-12-01", False)


def test_paths_and_bytes_are_accepted(tmp_path):
    path = tmp_path / "scan.png"
    path.write_bytes(b"image")
    service = FakeLlamaCloud()

    documents = make_converter(service).run(file_paths=[str(path)], files=[b"%PDF-1.7 raw"])["documents"]

    assert documents[0].metadata["file_path"] == str(path)
    assert documents[1].metadata["file_path"].endswith(".pdf")


def test_pages_are_ordered_and_joined():
    pages = [markdown_page(2, "two"), markdown_page(1, "one\x00")]
    service = FakeLlamaCloud(result={"markdown": {"pages": pages}})

    documents = make_converter(service, page_separator="\n---\n").run(files=[make_file()])["documents"]

    assert [document.content for document in documents] == ["one\n---\ntwo"]


def test_one_document_per_page_keeps_page_numbers_and_leaves_out_blank_pages():
    pages = [markdown_page(3, "three"), markdown_page(2, " \n"), markdown_page(1, "one")]
    service = FakeLlamaCloud(result={"markdown": {"pages": pages}})

    converter = make_converter(service, document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE)
    documents = converter.run(files=[make_file()])["documents"]

    assert [(document.metadata["page_number"], document.content) for document in documents] == [
        (1, "one"),
        (3, "three"),
    ]
    assert {document.metadata["llama_parse_pages"] for document in documents} == {3}


def test_fast_tier_reads_plain_text():
    service = FakeLlamaCloud(result={"text": {"pages": [{"page_number": 1, "text": "plain"}]}})

    documents = make_converter(service, tier="fast").run(files=[make_file()])["documents"]

    assert documents[0].content == "plain"
    assert service.expands == [["text"]]


@pytest.mark.parametrize(
    "result, message",
    [
        (
            {"markdown": {"pages": [markdown_page(1, "ok"), {"page_number": 2, "success": False, "error": "boom"}]}},
            "pages 2 of 2",
        ),
        ({"markdown": {"pages": []}}, "without returning any pages"),
        ({"markdown": None}, "without returning any pages"),
    ],
)
def test_incomplete_result_fails_and_is_deleted(result, message):
    service = FakeLlamaCloud(result=result)

    with pytest.raises(LlamaParseError, match=message):
        make_converter(service).run(files=[make_file()])

    assert service.cleanup_calls == [DELETE_JOB, DELETE_FILE]


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED"])
def test_unsuccessful_job_fails_with_its_reason_and_is_deleted(status):
    service = FakeLlamaCloud(statuses=[status], error_message="Corrupt file, see https://bucket.test/f?sig=abc")

    with pytest.raises(LlamaParseError, match=f"{status}: Corrupt file") as error:
        make_converter(service).run(files=[make_file()])

    assert "sig=abc" not in str(error.value)
    assert service.cleanup_calls == [DELETE_JOB, DELETE_FILE]


def test_job_that_does_not_end_in_time_is_cancelled_and_deleted():
    service = FakeLlamaCloud(statuses=["RUNNING"])

    # The poll interval is far longer than the limit, so a wait past the limit would hang the test.
    with pytest.raises(LlamaParseError, match="did not finish within 0.05 seconds .*RUNNING"):
        make_converter(service, max_poll_seconds=0.05, poll_interval_seconds=60).run(files=[make_file()])

    assert service.cleanup_calls == [CANCEL_JOB, DELETE_JOB, DELETE_FILE]


@pytest.mark.parametrize("delete_enabled", [True, False])
def test_cancelled_run_stops_the_job(delete_enabled):
    service = FakeLlamaCloud(statuses=["RUNNING"])

    def check_cancelled():
        if service.calls.count(f"GET {JOBS_PATH}/job-1") >= 2:
            raise CanceledException()

    converter = make_converter(service, delete_after_parse_enabled=delete_enabled)
    with pytest.raises(CanceledException):
        converter.model_copy(update={"check_cancelled": check_cancelled}).run(files=[make_file()])

    assert service.cleanup_calls == ([CANCEL_JOB, DELETE_JOB, DELETE_FILE] if delete_enabled else [CANCEL_JOB])


def test_run_cancelled_beforehand_uploads_nothing():
    service = FakeLlamaCloud()

    def check_cancelled():
        raise CanceledException()

    with pytest.raises(CanceledException):
        make_converter(service, check_cancelled=check_cancelled).run(files=[make_file()])

    assert service.calls == []


def test_delete_disabled_keeps_the_job_and_the_file():
    service = FakeLlamaCloud()

    make_converter(service, delete_after_parse_enabled=False).run(files=[make_file()])

    assert service.cleanup_calls == []


def test_file_is_deleted_when_the_job_does_not_start():
    detail = [{"loc": ["body", "tier"], "msg": "Unknown version", "input": "private input"}]
    service = FakeLlamaCloud(failures={f"POST {JOBS_PATH}": (422, {"detail": detail})})

    with pytest.raises(LlamaParseError, match="start the parse job: HTTP 422: body.tier: Unknown version") as error:
        make_converter(service).run(files=[make_file()])

    assert "private input" not in str(error.value)
    assert service.cleanup_calls == [DELETE_FILE]


def test_failed_cleanup_keeps_the_result_and_is_logged(caplog):
    failure = (500, {"detail": "try later"})
    service = FakeLlamaCloud(failures={DELETE_JOB: failure, DELETE_FILE: failure})

    with caplog.at_level(logging.WARNING):
        documents = make_converter(service).run(files=[make_file()])["documents"]

    assert documents[0].content == "# Title"
    assert service.cleanup_calls == [DELETE_JOB, DELETE_FILE]
    assert "delete job job-1" in caplog.text
    assert "delete file file-1" in caplog.text


def test_failed_cancel_neither_hides_the_error_nor_stops_the_deletion():
    service = FakeLlamaCloud(statuses=["RUNNING"], failures={CANCEL_JOB: (400, {"detail": "already completed"})})

    with pytest.raises(LlamaParseError, match="did not finish"):
        make_converter(service, max_poll_seconds=0.01).run(files=[make_file()])

    assert service.cleanup_calls == [CANCEL_JOB, DELETE_JOB, DELETE_FILE]


def test_empty_files_and_files_of_an_unknown_type_are_skipped_before_upload():
    service = FakeLlamaCloud()
    files = [make_file("empty.pdf", b""), BytesIO(b"unknown"), make_file()]

    documents = make_converter(service).run(files=files, metadata=[{"n": n} for n in range(len(files))])["documents"]

    assert [document.metadata["n"] for document in documents] == [len(files) - 1]
    assert len(service.uploads) == 1


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [(True, "Invoice 2044\n\nBody\n\nPage 1\n\nEnd"), (False, "Body\n\nEnd")],
)
def test_headers_and_footers_are_kept_around_their_page_unless_disabled(enabled, expected):
    first = {**markdown_page(1, "Body"), "header": "Invoice 2044", "footer": "Page 1"}
    service = FakeLlamaCloud(result={"markdown": {"pages": [first, markdown_page(2, "End")]}})

    documents = make_converter(service, headers_and_footers_enabled=enabled).run(files=[make_file()])["documents"]

    assert documents[0].content == expected


def test_file_without_text_is_skipped():
    service = FakeLlamaCloud(result={"markdown": {"pages": [markdown_page(1, " \n")]}})

    with pytest.raises(FileSkippedError, match="no text"):
        make_converter(service).run(files=[make_file()])

    assert service.cleanup_calls == [DELETE_JOB, DELETE_FILE]


def test_api_key_stays_out_of_errors_and_logs(caplog):
    failure = (401, {"detail": f"Invalid API key {API_KEY}"})
    service = FakeLlamaCloud(failures={f"POST {JOBS_PATH}": failure, DELETE_FILE: failure})

    with caplog.at_level(logging.DEBUG), pytest.raises(LlamaParseError, match="HTTP 401: Invalid API key") as error:
        make_converter(service).run(files=[make_file()])

    assert API_KEY not in str(error.value)
    assert "delete file file-1" in caplog.text
    assert API_KEY not in caplog.text
