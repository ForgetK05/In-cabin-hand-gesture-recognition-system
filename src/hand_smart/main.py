"""CLI entry point for Hand_smart server and Model Hub operations."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from hand_smart.config import load_app_config, resolve_project_root
from hand_smart.models_hub import ModelRegistry
from hand_smart.web import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hand-smart",
        description="Hệ thống điều khiển cử chỉ tay & Model Hub tiếp nhận kết quả Colab",
    )
    sub = parser.add_subparsers(dest="command")

    serve_p = sub.add_parser("serve", help="Khởi chạy Web Dashboard (mặc định)")
    serve_p.add_argument("--host", default=None, help="Bind host (mặc định từ configs/default.yaml)")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port (mặc định 8000)")
    serve_p.add_argument("--mock-camera", action="store_true", help="Dùng camera giả lập thay webcam thật")
    serve_p.add_argument("--camera", default=None, help="Chọn sẵn camera_id khi khởi động")

    imp_p = sub.add_parser("import-model", help="Nhập file .pt hoặc .zip từ Colab vào Model Hub")
    imp_p.add_argument("path", help="Đường dẫn tới file .pt hoặc .zip")
    imp_p.add_argument("--name", default=None, help="Tên hiển thị tùy chỉnh cho model")
    imp_p.add_argument("--no-smoke-test", action="store_true", help="Bỏ qua bước chạy thử GPU/CPU")

    scan_p = sub.add_parser("scan-models", help="Quét thư mục models/inbox và nhập toàn bộ model")
    scan_p.add_argument("--no-smoke-test", action="store_true", help="Bỏ qua bước chạy thử")

    return parser


def cli(argv: list[str] | None = None) -> int:
    import sys

    raw_args = list(sys.argv[1:] if argv is None else argv)
    known_cmds = {"serve", "import-model", "scan-models", "-h", "--help"}
    if not raw_args or raw_args[0] not in known_cmds:
        raw_args = ["serve", *raw_args]

    parser = build_parser()
    args = parser.parse_args(raw_args)
    cmd = args.command or "serve"
    root = resolve_project_root()

    if cmd == "import-model":
        registry = ModelRegistry(root / "models")
        manifest = registry.import_file(
            Path(args.path),
            custom_name=args.name,
            run_smoke_test=not args.no_smoke_test,
        )
        print(
            f"[OK] Imported '{manifest.model_id}' | role={manifest.role} | "
            f"classes={manifest.num_classes} | smoke_ok={manifest.smoke_test_ok}"
        )
        if manifest.warnings:
            for w in manifest.warnings:
                print(f"  [WARN] {w}")
        return 0

    if cmd == "scan-models":
        registry = ModelRegistry(root / "models")
        imported = registry.scan_inbox(run_smoke_test=not args.no_smoke_test)
        print(f"[OK] Imported {len(imported)} model(s) from models/inbox.")
        for m in imported:
            print(
                f"  - {m.model_id}: role={m.role}, classes={m.num_classes}, "
                f"smoke_ok={m.smoke_test_ok} ({m.smoke_test_message})"
            )
            for w in m.warnings:
                print(f"      [WARN] {w}")
        return 0

    # Default: serve
    cfg = load_app_config(root)
    host = getattr(args, "host", None) or cfg.web.host
    port = getattr(args, "port", None) or cfg.web.port
    mock_camera = bool(getattr(args, "mock_camera", False))
    cam_id = getattr(args, "camera", None)

    app = create_app(project_root=root, mock_camera=mock_camera)
    if cam_id:
        app.state.orchestrator.cameras_cfg.active_camera_id = cam_id

    print(f"[Hand_smart] Starting Web Dashboard at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
