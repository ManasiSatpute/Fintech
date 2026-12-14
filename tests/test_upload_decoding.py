import pytest
from fastapi.testclient import TestClient

from bond_trade_extractor import app


ANDROID_CHAT_LINE = "11/08/2026, 10:00 - Sender: Buy 5 Cr 6.65 GS 2026"


@pytest.mark.parametrize(
    "content",
    [
        ANDROID_CHAT_LINE.encode("utf-8"),
        b"\xef\xbb\xbf" + ANDROID_CHAT_LINE.encode("utf-8"),
        ANDROID_CHAT_LINE.encode("utf-16"),
        b"\xfe\xff" + ANDROID_CHAT_LINE.encode("utf-16-be"),
        ANDROID_CHAT_LINE.encode("utf-16-le"),
        ANDROID_CHAT_LINE.encode("utf-16-be"),
    ],
    ids=(
        "utf8",
        "utf8-bom",
        "utf16-le-bom",
        "utf16-be-bom",
        "utf16-le",
        "utf16-be",
    ),
)
def test_upload_decodes_export_encodings_and_uses_main_parser(content):
    with TestClient(app.app) as client:
        response = client.post(
            "/upload",
            files={"file": ("android-export.txt", content, "text/plain")},
        )

    assert response.status_code == 200
    result = response.json()
    assert result["parsed_count"] == 1
    assert result["messages"][0]["message_text"] == "Buy 5 Cr 6.65 GS 2026"
    assert result["messages"][0]["sender"] == "Sender"
    assert result["messages"][0]["timestamp"].startswith("2026-08-11T10:00:00")


def test_upload_replaces_invalid_utf8_bytes():
    content = b"11/08/2026, 10:00 - Sender: text \xff"
    with TestClient(app.app) as client:
        response = client.post(
            "/upload",
            files={"file": ("invalid-utf8.txt", content, "text/plain")},
        )

    assert response.status_code == 200
    assert response.json()["messages"][0]["message_text"] == "text \ufffd"
