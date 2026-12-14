from io import BytesIO
from unittest.mock import patch

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.converters import LLMPDFConverter, MultiFileTypeConverter
from dynamiq.nodes.llms import OpenAI
from dynamiq.nodes.splitters import AutoSplitter
from dynamiq.types import Document

MARKDOWN_FROM_PDF = "# Dosing\n\nGive 15 mg/kg.\n\n# Monitoring\n\nCheck trough levels before the fourth dose."


def test_llm_pdf_output_is_marked_as_markdown_and_split_by_headers():
    llm_converter = LLMPDFConverter(llm=OpenAI(connection=OpenAIConnection(api_key="test"), model="gpt-4o-mini"))
    converter = MultiFileTypeConverter(converters=[llm_converter])
    pdf = BytesIO(b"%PDF-1.4\n%%EOF\n")
    pdf.name = "protocol.pdf"

    with patch.object(
        LLMPDFConverter, "execute", return_value={"documents": [Document(content=MARKDOWN_FROM_PDF, metadata={})]}
    ):
        result = converter.run(input_data={"files": [pdf]})
    documents = result.output["documents"]
    chunks = AutoSplitter().run(input_data={"documents": documents}).output["documents"]

    assert documents[0].metadata["file_type"] == "markdown"
    assert {chunk.metadata["splitter_strategy"] for chunk in chunks} == {"markdown_header"}
    assert [chunk.metadata.get("h1") for chunk in chunks] == ["Dosing", "Monitoring"]
