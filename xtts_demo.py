"""XTTS Fine-tune WebUI v2.0.0 launcher (FastAPI + embedded Finetune SPA)."""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time
import webbrowser

import uvicorn

from xtts_finetune import __version__
from xtts_finetune.server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"XTTS Fine-tune WebUI v{__version__} (FastAPI + embedded Studio SPA)\n\n"
            "Example:\n"
            "  python xtts_demo.py --port 5003\n"
            "  python xtts_demo.py --host 0.0.0.0 --port 5003 --out_path ./finetune_models"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5003,
        help="Port to serve the WebUI and API on (default: 5003).",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=str(Path.cwd() / "finetune_models"),
        help="Output directory for datasets, checkpoints, and exports (default: ./finetune_models).",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default=str(Path.cwd() / "models"),
        help="Models directory for exporting/activating fine-tuned models (default: ./models).",
    )
    parser.add_argument(
        "--audio_folder_path",
        type=str,
        default="",
        help="Optional default folder containing source audio files.",
    )
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="large-v3",
        help="Default Whisper model name (informational; selectable in UI).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        default=False,
        help="Automatically open the WebUI in the default browser.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    app = create_app(
        out_path=Path(args.out_path),
        models_dir=Path(args.models_dir),
        audio_folder_path=Path(args.audio_folder_path) if args.audio_folder_path else None,
    )

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{args.port}"
    print(f"XTTS Fine-tune WebUI v{__version__} starting on {url}")
    print(f"  Output path : {Path(args.out_path).resolve()}")
    print(f"  Models dir  : {Path(args.models_dir).resolve()}")
    print(f"  API docs    : {url}/api/docs")

    if args.open:
        def _open_browser() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
