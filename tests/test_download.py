"""Download fallbacks against a local HTTP server (no internet)."""
import hashlib
import http.server
import io
import threading
import zipfile

import pytest

from artis.download import download_file

PAYLOAD = b"PK-fake-data-zip" * 1000
MD5 = hashlib.md5(PAYLOAD).hexdigest()


def _wrapper() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("data_part_9.zip", PAYLOAD)
    return buf.getvalue()


class Handler(http.server.BaseHTTPRequestHandler):
    routes = {"/ok": (200, PAYLOAD), "/broken": (500, b"error"), "/errorpage": (200, b'{"code": 500}'),
              "/folder": (200, _wrapper())}

    def do_GET(self):
        code, body = self.routes.get(self.path, (404, b""))
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_direct_route(server, tmp_path):
    p = download_file([f"{server}/ok"], tmp_path / "data_part_9.zip", len(PAYLOAD), MD5, retries=1)
    assert p.read_bytes() == PAYLOAD


def test_falls_back_to_folder_zip_and_rejects_error_pages(server, tmp_path):
    p = download_file([f"{server}/broken", f"{server}/errorpage"], tmp_path / "data_part_9.zip", len(PAYLOAD), MD5,
                      retries=1, wrapped_url=f"{server}/folder")
    assert p.read_bytes() == PAYLOAD
    assert sorted(x.name for x in tmp_path.iterdir()) == ["data_part_9.zip"]  # no .part / .wrapper left


def test_gives_up_with_clear_error(server, tmp_path):
    with pytest.raises(RuntimeError, match="could not download"):
        download_file([f"{server}/errorpage"], tmp_path / "data_part_9.zip", len(PAYLOAD), MD5, retries=1)
