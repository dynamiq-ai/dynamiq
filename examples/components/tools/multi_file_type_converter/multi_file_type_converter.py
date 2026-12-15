"""Convert files of several types in one node, the way a knowledge base ingests uploads.

MultiFileTypeConverter picks a converter for each file by its type. A file with no text, such as a scanned PDF, fails
the run unless a fallback converter that reads images (LLMPDFConverter, for example) is configured.
"""

from io import BytesIO
from pathlib import Path

from dynamiq import Workflow
from dynamiq.flows import Flow
from dynamiq.nodes.converters import MultiFileTypeConverter

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "extra_data"
SAMPLE_FILES = ["file.docx", "file.pptx", "file.md", "file.html", "file.pdf"]


def convert(files: list[BytesIO]) -> list[dict]:
    converter = MultiFileTypeConverter()
    workflow = Workflow(flow=Flow(nodes=[converter]))

    result = workflow.run(input_data={"files": files})
    if result.status.value != "success":
        raise RuntimeError(f"Conversion failed: {result.output[converter.id]['error']['message']}")
    return result.output[converter.id]["output"]["documents"]


def load(name: str) -> BytesIO:
    file = BytesIO((SAMPLES_DIR / name).read_bytes())
    file.name = name
    return file


if __name__ == "__main__":
    documents = convert([load(name) for name in SAMPLE_FILES])
    for document in documents:
        preview = " ".join(document["content"].split())[:80]
        print(f"{document['metadata']['file_path']}: {len(document['content'])} characters | {preview}")
