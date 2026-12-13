from types import SimpleNamespace

from src.agent.attachments import attachment_messages
from src.studio import media

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"
    b"\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05"
    b"\xfe\x02\xfe\xa7V\xbd\xfa\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_stage_and_prompt_inline_small_text_and_flag_images(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    note = tmp_path / "notes.py"
    note.write_text("print('hi')\n")
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)
    staged = media.stage_attachments(ws, [note, shot, tmp_path / "missing.txt"])
    assert [item["kind"] for item in staged] == ["text", "image"]
    assert all((ws / item["path"]).is_file() for item in staged)
    assert staged[0]["path"].startswith(".daena/attachments/")
    prompt = media.build_prompt("look", staged, ws)
    assert prompt.startswith("look")
    assert "print('hi')" in prompt and "image is attached" in prompt
    assert media.image_paths(staged) == [staged[1]["path"]]
    assert media.build_prompt("plain", [], ws) == "plain"


def test_big_text_is_truncated_and_fenced_safely(tmp_path):
    ws = tmp_path
    big = tmp_path / "big.md"
    big.write_text("```\n" + "x" * 50_000)
    staged = media.stage_attachments(ws, [big])
    prompt = media.build_prompt("q", staged, ws)
    assert "truncated" in prompt
    assert len(prompt) < media.INLINE_FILE_CHARS + 1500
    assert "````" in prompt  # longer fence than the ``` inside the file


def test_extract_images_finds_markdown_and_bare_paths(tmp_path):
    (tmp_path / "out").mkdir()
    a, b = tmp_path / "out" / "chart.png", tmp_path / "shot.jpg"
    a.write_bytes(PNG)
    b.write_bytes(PNG)
    text = "Saved ![plot](out/chart.png) and also shot.jpg, not http://x.io/a.png or nope.png"
    found = media.extract_images(text, tmp_path)
    assert found == [a.resolve(), b.resolve()]
    assert media.extract_images(text, None) == []


def test_written_paths_and_meter_helpers():
    assert media.written_paths("write_file", {"file_path": "a.py"}) == ["a.py"]
    patch = "*** Begin Patch\n*** Add File: x/new.txt\n*** Update File: y.py\n"
    assert media.written_paths("apply_patch", {"patch": patch}) == ["x/new.txt", "y.py"]
    assert media.written_paths("read_file", {"path": "a"}) == []
    assert media.format_tokens(950) == "950"
    assert media.format_tokens(12_400) == "12.4k"
    assert media.format_tokens(32_768) == "32.8k"
    assert media.format_tokens(128_000) == "128k"
    assert media.meter_level(10, 100) == "ok"
    assert media.meter_level(75, 100) == "warn"
    assert media.meter_level(95, 100) == "high"
    assert media.meter_text(3276, 32768) == "10% · 3.3k / 32.8k"


def _loop(root, provider):
    return SimpleNamespace(
        _workspace_root=root,
        llm=SimpleNamespace(provider_name=provider),
        config={"llm": {"provider": provider}},
    )


def test_attachment_messages_use_each_providers_image_shape(tmp_path):
    folder = tmp_path / ".daena" / "attachments"
    folder.mkdir(parents=True)
    (folder / "a.png").write_bytes(PNG)
    outside = tmp_path / "secret.png"
    outside.write_bytes(PNG)
    task = SimpleNamespace(
        metadata={"image_paths": [".daena/attachments/a.png", "secret.png", "../x.png"]}
    )
    ollama = attachment_messages(_loop(tmp_path, "ollama"), task)
    assert len(ollama[0]["images"]) == 1  # the file outside attachments is ignored
    groq = attachment_messages(_loop(tmp_path, "groq"), task)
    assert groq[0]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    gemini = attachment_messages(_loop(tmp_path, "gemini"), task)
    assert gemini[0]["computer_image"]
    assert attachment_messages(_loop(tmp_path, "unknown"), task) == []
    assert (
        attachment_messages(_loop(tmp_path, "groq"), SimpleNamespace(metadata={})) == []
    )
