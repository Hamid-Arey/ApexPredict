"""Command-line entry points for forecasting, importing, and serving ApexPredict."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="apexpredict", description="Formula 1 outcome forecasting and evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "train", "predict", "fetch"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, default=None, help="Race results CSV (default: data/races.csv)")
        if name in ("serve", "train", "predict"):
            command.add_argument("--preview", action="store_true", help="Force the fixed-weight heuristic preview")
        if name == "serve":
            command.add_argument("--port", type=int, default=8000)
            command.add_argument("--host", default="127.0.0.1")
        if name == "predict":
            command.add_argument("--grid", type=Path, required=True, help="JSON file containing a grid entries array")
            command.add_argument("--circuit", required=True)
        if name == "fetch":
            command.add_argument("--start", type=int, default=2022)
            command.add_argument("--end", type=int, default=2024)
    args = parser.parse_args(argv)
    from .service import DEFAULT_DATA, PredictionService
    try:
        if args.command == "fetch":
            from .ingest import fetch_results
            print(json.dumps(fetch_results(args.start, args.end, args.data or DEFAULT_DATA), indent=2))
            return
        if args.command == "serve" and not args.preview and all(importlib.util.find_spec(name) for name in ("fastapi", "uvicorn", "pandas", "numpy", "sklearn", "multipart")):
            import uvicorn
            from .api import create_app
            print(f"ApexPredict F1 | ML dashboard: http://{args.host}:{args.port}", flush=True)
            uvicorn.run(create_app(args.data), host=args.host, port=args.port, log_level="info")
            return
        service = PredictionService(args.data, preview=args.preview)
        if args.command == "train":
            print(json.dumps(service.dashboard()["model"], indent=2))
        elif args.command == "predict":
            entries = json.loads(args.grid.read_text(encoding="utf-8"))
            print(json.dumps(service.predict(entries, args.circuit), indent=2))
        else:
            from .server import create_server
            server = create_server(service, args.host, args.port)
            engine = "Heuristic preview (install requirements.txt for ML)" if service.preview else "Machine learning"
            print(f"\nApexPredict F1 | {engine}\nOpen http://{args.host}:{args.port}\nPress Ctrl+C to stop.\n", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nApexPredict stopped.")
            finally:
                server.server_close()
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"ApexPredict: {exc}\n")


if __name__ == "__main__":
    main()
