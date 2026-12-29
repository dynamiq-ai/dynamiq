"""Live LlamaParse test (requires the LLAMA_CLOUD_API_KEY of an EU account; costs a few credits)."""

import os
from io import BytesIO

import pytest
from llama_cloud import NotFoundError
from reportlab.pdfgen import canvas

from dynamiq.connections import LlamaCloud
from dynamiq.nodes.converters import LlamaParseFileConverter
from dynamiq.runnables import RunnableStatus

EU_URL = "https://api.cloud.eu.llamaindex.ai"


@pytest.fixture
def connection():
    if not os.getenv("LLAMA_CLOUD_API_KEY"):
        pytest.skip("LLAMA_CLOUD_API_KEY is not set; skipping live LlamaParse test.")
    return LlamaCloud(url=EU_URL)


@pytest.mark.integration
@pytest.mark.parametrize("tier", ["fast", "cost_effective"])
def test_a_pdf_is_parsed_in_the_eu_and_then_deleted(connection, tier, monkeypatch):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in ("Invoice DQ 4821", "Total 1530 EUR"):
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    buffer.name = "invoice.pdf"
    node = LlamaParseFileConverter(connection=connection, tier=tier)
    uploaded = []
    create_file = node.client.files.create

    def record_file(**kwargs):
        uploaded.append(create_file(**kwargs))
        return uploaded[-1]

    monkeypatch.setattr(node.client.files, "create", record_file)

    result = node.run(input_data={"files": [buffer]})

    assert result.status == RunnableStatus.SUCCESS, result.error
    (document,) = result.output["documents"]
    assert "4821" in document.content
    assert "1530" in document.content
    assert document.metadata["llama_parse_pages"] == 2
    with pytest.raises(NotFoundError):
        node.client.parsing.get(document.metadata["llama_parse_job_id"])
    with pytest.raises(NotFoundError):
        node.client.files.retrieve(uploaded[0].id)
