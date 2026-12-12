from io import BytesIO
from unittest.mock import patch

from dynamiq.connections import OpenAI as OpenAIConnection
from dynamiq.nodes.converters import LLMPDFConverter
from dynamiq.nodes.converters.llm_text_extractor import DocumentCreationMode
from dynamiq.nodes.llms import OpenAI
from dynamiq.runnables import RunnableConfig, RunnableStatus


def test_llm_pdf_converter_separates_pages_in_one_document():
    converter = LLMPDFConverter(llm=OpenAI(connection=OpenAIConnection(api_key="test"), model="gpt-4o-mini"))
    pages = [{"content": "Filter QF-03"}, {"content": "Page two"}]

    with (
        patch.object(LLMPDFConverter, "_convert_images_to_urls", return_value=["page-1", "page-2"]),
        patch.object(LLMPDFConverter, "perform_llm_extraction", return_value=pages),
    ):
        documents = converter._process_images(images=[None, None], metadata={}, config=RunnableConfig())

    assert documents[0].content == "Filter QF-03\nPage two"


def test_llm_pdf_converter_numbers_pages_without_changing_the_callers_metadata():
    converter = LLMPDFConverter(
        llm=OpenAI(connection=OpenAIConnection(api_key="test"), model="gpt-4o-mini"),
        document_creation_mode=DocumentCreationMode.ONE_DOC_PER_PAGE,
    )
    converter._convert_from_bytes = lambda data: ["page-1", "page-2", "page-3"]
    pages = [{"content": "Page one"}, {"content": "Page two"}, {"content": "Page three"}]
    pdf = BytesIO(b"%PDF-1.4")
    pdf.name = "report.pdf"
    metadata = [{"tenant": "acme"}]

    with (
        patch.object(LLMPDFConverter, "_convert_images_to_urls", side_effect=lambda images: images),
        patch.object(LLMPDFConverter, "perform_llm_extraction", return_value=pages),
    ):
        result = converter.run(input_data={"files": [pdf], "metadata": metadata})

    assert result.status == RunnableStatus.SUCCESS
    assert [(document.metadata["page_number"], document.content) for document in result.output["documents"]] == [
        (1, "Page one"),
        (2, "Page two"),
        (3, "Page three"),
    ]
    assert all(document.metadata["filename"] == "report.pdf" for document in result.output["documents"])
    assert metadata == [{"tenant": "acme"}]
