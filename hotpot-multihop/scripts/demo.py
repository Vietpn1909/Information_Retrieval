"""[M5 – Vinh] Trang demo: gõ câu hỏi, chọn cấu hình, xem đoạn văn xếp hạng và trace từng hop.

Chỉ dùng thư viện chuẩn. Mở http://127.0.0.1:8000 sau khi chạy:
  uv run python scripts/demo.py
"""

from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any

from hmr.common.config import load_config
from hmr.common.log import setup_logging
from hmr.eval.demo import DemoService

logger = logging.getLogger("demo")

MAX_BODY = 10_000  # byte


def make_handler(service: DemoService, page: bytes, default_k: int) -> type[BaseHTTPRequestHandler]:
    """Handler gắn với một ``DemoService``."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 — tên do http.server quy định
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/meta":
                self._json(200, {"configs": service.configs(), "examples": service.examples(), "k": default_k})
            else:
                self._json(404, {"error": "Không có trang này"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/search":
                self._json(404, {"error": "Không có trang này"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._json(413, {"error": "Câu hỏi quá dài"})
                return
            try:
                body = json.loads(self.rfile.read(length))
                self._json(200, service.search(str(body["question"]), str(body["config"]), int(body.get("k", default_k))))
            except (KeyError, ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc).strip("'\"")})
            except Exception:  # lỗi nạp model / chỉ mục: báo lên trang thay vì treo
                logger.exception("Lỗi khi tìm kiếm")
                self._json(500, {"error": "Lỗi hệ thống, xem log của server"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.info("%s", format % args)

    return Handler


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu | cuda cho dense / rerank")
    parser.add_argument("--config-file", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config_file)
    if args.device and "dense" in cfg:
        cfg["dense"]["device"] = args.device
    dcfg = cfg["demo"]
    service = DemoService(cfg)
    page = files("hmr.eval").joinpath("demo.html").read_bytes()
    address = (dcfg["host"], args.port or int(dcfg["port"]))
    server = ThreadingHTTPServer(address, make_handler(service, page, int(dcfg["k"])))
    logger.info("Demo sẵn sàng: http://%s:%d (Ctrl+C để dừng)", *address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Đã dừng")


if __name__ == "__main__":
    main()
