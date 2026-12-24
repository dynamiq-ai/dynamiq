import pytest

from dynamiq.clients.dynamiq import DynamiqTracingClient


@pytest.mark.parametrize("base_url", ["https://gw.example.test/dynamiq", "https://gw.example.test/dynamiq/"])
def test_sync_traces_keep_the_base_url_path(requests_mock, base_url):
    requests_mock.post("https://gw.example.test/dynamiq/v1/traces", status_code=200)

    DynamiqTracingClient(base_url=base_url, access_key="key")._send_traces_sync([])

    assert requests_mock.call_count == 1
    assert requests_mock.last_request.url == "https://gw.example.test/dynamiq/v1/traces"
