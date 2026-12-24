from io import BytesIO

import pytest

from dynamiq import Workflow, connections
from dynamiq.flows import Flow
from dynamiq.nodes.audio import ElevenLabsSTS, ElevenLabsTTS, Voices
from dynamiq.runnables import RunnableStatus


def test_workflow_with_elevenlabstts(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    model="eleven_monolingual_v1",
                    stability=0.5,
                    similarity_boost=0.5,
                )
            ]
        ),
    )

    data = {"text": "Mock text", "output_file_name": "audio.mp3"}
    call_mock = requests_mock.post(
        url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text
    )
    response = wf_elevenlabs.run(input_data=data)

    assert response.status == RunnableStatus.SUCCESS
    assert response.input == data

    node_output = response.output[wf_elevenlabs.flow.nodes[0].id]
    assert node_output["status"] == RunnableStatus.SUCCESS.value
    assert node_output["input"] == data

    assert node_output["output"]["content"] == mock_elevenlabs_response_text

    assert "files" in node_output["output"]
    assert isinstance(node_output["output"]["files"], list)
    assert len(node_output["output"]["files"]) == 1

    audio_file = node_output["output"]["files"][0]
    assert isinstance(audio_file, BytesIO)
    assert audio_file.name == "audio.mp3"
    assert audio_file.content_type == "audio/mpeg"
    assert audio_file.read() == mock_elevenlabs_response_text

    expected_headers = connection.headers | {"xi-api-key": connection.api_key}
    expected_data = connection.data | {
        "model_id": "eleven_monolingual_v1",
        "text": data["text"],
        "voice_settings": {
            "similarity_boost": 0.5,
            "stability": 0.5,
            "style": 0,
            "use_speaker_boost": True,
        },
    }

    assert call_mock.call_count == 1
    assert call_mock.last_request.url == connection.url + Voices.Dave
    assert call_mock.last_request.json() == expected_data
    for header, value in expected_headers.items():
        assert call_mock.last_request.headers.get(header) == value


def test_workflow_with_elevenlabstts_custom_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="custom_tts_audio.mp3",
                )
            ]
        ),
    )

    data = {"text": "Mock text", "output_file_name": "custom_tts_audio.mp3"}
    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data=data)

    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "custom_tts_audio.mp3"


def test_workflow_with_elevenlabstts_uses_default_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"text": "Mock text"})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "audio.mp3"


def test_workflow_with_elevenlabstts_uses_node_level_output_filename_when_input_is_none(
    mock_elevenlabs_response_text, requests_mock
):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_tts.mp3",
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"text": "Mock text", "output_file_name": None})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "node_level_tts.mp3"


def test_workflow_with_elevenlabstts_uses_node_level_output_filename_when_input_omitted(
    mock_elevenlabs_response_text, requests_mock
):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_tts.mp3",
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"text": "Mock text"})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "node_level_tts.mp3"


@pytest.mark.parametrize("audio", [b"bytes_data", BytesIO(b"bytes_data"), b"\xff\xfb\x90\xc4\x00\x00\n\xddu"])
def test_workflow_with_elevenlabssts(
    mock_elevenlabs_response_text, requests_mock, audio
):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    stability=0.5,
                    similarity_boost=0.5,
                )
            ]
        ),
    )

    data = {"audio": audio, "output_file_name": "audio.mp3"}
    call_mock = requests_mock.post(
        url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text
    )
    response = wf_elevenlabs.run(input_data=data)

    assert response.status == RunnableStatus.SUCCESS
    assert response.input == data

    node_output = response.output[wf_elevenlabs.flow.nodes[0].id]
    assert node_output["status"] == RunnableStatus.SUCCESS.value
    assert node_output["input"] == data

    assert node_output["output"]["content"] == mock_elevenlabs_response_text

    assert "files" in node_output["output"]
    assert isinstance(node_output["output"]["files"], list)
    assert len(node_output["output"]["files"]) == 1

    audio_file = node_output["output"]["files"][0]
    assert isinstance(audio_file, BytesIO)
    assert audio_file.name == "audio.mp3"
    assert audio_file.content_type == "audio/mpeg"
    assert audio_file.read() == mock_elevenlabs_response_text

    expected_headers = connection.headers | {"xi-api-key": connection.api_key}

    assert call_mock.called_once
    assert call_mock.last_request.url == connection.url + Voices.Dave
    for header, value in expected_headers.items():
        assert call_mock.last_request.headers.get(header) == value


def test_workflow_with_elevenlabssts_custom_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="custom_sts_audio.mp3",
                )
            ]
        ),
    )

    data = {"audio": b"bytes_data", "output_file_name": "custom_sts_audio.mp3"}
    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data=data)

    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "custom_sts_audio.mp3"


def test_workflow_with_elevenlabssts_uses_default_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"audio": b"bytes_data"})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "audio.mp3"


def test_workflow_with_elevenlabssts_uses_node_level_output_filename_when_input_is_none(
    mock_elevenlabs_response_text, requests_mock
):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_sts.mp3",
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"audio": b"bytes_data", "output_file_name": None})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "node_level_sts.mp3"


def test_workflow_with_elevenlabssts_uses_node_level_output_filename_when_input_omitted(
    mock_elevenlabs_response_text, requests_mock
):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_sts.mp3",
                )
            ]
        ),
    )

    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data={"audio": b"bytes_data"})
    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "node_level_sts.mp3"


def test_workflow_with_elevenlabstts_input_schema_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/text-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsTTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_name.mp3",
                )
            ]
        ),
    )

    data = {"text": "Mock text", "output_file_name": "input_level_name.mp3"}
    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data=data)

    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "input_level_name.mp3"


def test_workflow_with_elevenlabssts_input_schema_output_filename(mock_elevenlabs_response_text, requests_mock):
    connection = connections.ElevenLabs(
        url="https://api.elevenlabs.io/v1/speech-to-speech/",
        api_key="api-key",
        headers={"Accept": "audio/mpeg", "Content-Type": "application/json"},
    )
    wf_elevenlabs = Workflow(
        flow=Flow(
            nodes=[
                ElevenLabsSTS(
                    name="elevenlabs",
                    connection=connection,
                    voice_id=Voices.Dave,
                    output_file_name="node_level_name.mp3",
                )
            ]
        ),
    )

    data = {"audio": b"bytes_data", "output_file_name": "input_level_name.mp3"}
    requests_mock.post(url=connection.url + Voices.Dave, content=mock_elevenlabs_response_text)
    response = wf_elevenlabs.run(input_data=data)

    audio_file = response.output[wf_elevenlabs.flow.nodes[0].id]["output"]["files"][0]
    assert audio_file.name == "input_level_name.mp3"


@pytest.mark.parametrize(
    "url",
    [
        "https://api.elevenlabs.io/v1",
        "https://api.elevenlabs.io/v1/",
        "https://api.elevenlabs.io/v1/text-to-speech",
        "https://api.elevenlabs.io/v1/text-to-speech/",
        "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        f"https://api.elevenlabs.io/v1/text-to-speech/{Voices.Dave.value}",
    ],
)
def test_elevenlabstts_request_url(mock_elevenlabs_response_text, requests_mock, url):
    connection = connections.ElevenLabs(url=url, api_key="api-key")
    call_mock = requests_mock.post(
        url=f"https://api.elevenlabs.io/v1/text-to-speech/{Voices.Dave.value}",
        content=mock_elevenlabs_response_text,
    )
    node = ElevenLabsTTS(name="elevenlabs", connection=connection, voice_id=Voices.Dave.value)

    response = node.run(input_data={"text": "Mock text"})

    assert response.status == RunnableStatus.SUCCESS
    assert call_mock.called_once


@pytest.mark.parametrize(
    "voice, voice_id",
    [(Voices.Sarah, "OZ0L6eISlOejga3XjDFt"), (Voices.Charlie, "jSuBIjxMKhqIfb0wCK1F")],
)
def test_elevenlabs_expiring_voices_use_replacement_ids(requests_mock, voice, voice_id):
    connection = connections.ElevenLabs(api_key="api-key")
    call_mock = requests_mock.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}", content=b"mp3")
    node = ElevenLabsTTS(connection=connection, voice_id=voice)

    response = node.run(input_data={"text": "Mock text"})

    assert response.status == RunnableStatus.SUCCESS
    assert call_mock.called_once
