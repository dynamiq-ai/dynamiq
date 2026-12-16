import os
from io import BytesIO
from pathlib import Path

from dynamiq import Workflow
from dynamiq.connections.managers import get_connection_manager

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "extra_data"
files = [SAMPLES_DIR / name for name in ("file.docx", "file.pptx", "file.md", "file.html", "file.pdf")]

if __name__ == "__main__":
    yaml_file_path = os.path.join(os.path.dirname(__file__), "config_default.yaml")

    with get_connection_manager() as cm:
        wf = Workflow.from_yaml_file(file_path=yaml_file_path, connection_manager=cm, init_components=True)

        files_data = []
        for file_path in files:
            with open(file_path, "rb") as f:
                file_data = BytesIO(f.read())
                file_data.name = os.path.basename(file_path)
                files_data.append(file_data)

        result = wf.run(input_data={"files": files_data})
        print(result)
