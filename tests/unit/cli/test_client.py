from dynamiq.cli.client import ApiClient
from dynamiq.cli.config import Settings


def test_requests_name_the_cli(requests_mock):
    requests_mock.get("https://api.example.test/v1/projects", json={"data": []})

    ApiClient(Settings(api_host="https://api.example.test", api_key="pat")).get("/v1/projects")

    assert requests_mock.last_request.headers["User-Agent"].startswith("dynamiq-cli/")
    assert requests_mock.last_request.headers["Authorization"] == "Bearer pat"


def test_requests_keep_the_api_host_path(requests_mock):
    requests_mock.get("https://gw.example.test/dynamiq/v1/projects", json={"data": []})

    ApiClient(Settings(api_host="https://gw.example.test/dynamiq", api_key="pat")).get("/v1/projects")

    assert requests_mock.last_request.url == "https://gw.example.test/dynamiq/v1/projects"
