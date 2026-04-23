from src.parser import MeyarDocParser


def test_clean_block_removes_signature_lines():
    parser = MeyarDocParser()
    raw = "Clause text\nSIGNATURE: John Doe\nNAME: Jane Doe\nBody remains"

    cleaned = parser.clean_block(raw)

    assert "SIGNATURE:" not in cleaned
    assert "NAME:" not in cleaned
    assert "Clause text" in cleaned
    assert "Body remains" in cleaned


def test_get_smart_chunks_skips_empty_chunks_on_large_paragraph():
    parser = MeyarDocParser()
    raw = "A" * 1200

    chunks = parser.get_smart_chunks(raw, chunk_size=1000)

    assert chunks
    assert all(chunk.strip() for chunk in chunks)
