# uv run python server.py

import os
import json
import argparse
import hashlib
import re
import secrets
from pathlib import Path
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from datetime import datetime

# ---------------------
# Parse command-line args
# ---------------------
parser = argparse.ArgumentParser()
parser.add_argument("--logdir", type=str, default="logs", help="Path to directory to which we will save data")
parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
parser.add_argument("--port", type=int, default=8000, help="Server port")
parser.add_argument("--no_reload", action="store_true", help="Disable auto-reload")
args, unknown = parser.parse_known_args() # ignore uvicorn args

SESSION_KEY = re.compile(r"[0-9a-f]{32}")
PARTICIPANT_CODE = re.compile(r"[A-Za-z]{3}")


def recording_id(session_key, participant_code=None):
    """Derive a stable opaque recording name without embedding client text."""
    digest = hashlib.sha256(bytes.fromhex(session_key)).hexdigest()[:32]
    prefix = f"{participant_code}-" if participant_code else ""
    return f"{prefix}session-{digest}"


# Directory for logs
LOG_DIR = Path(args.logdir)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------
# FastAPI app
# ---------------------
app = FastAPI()

@app.middleware("http")
async def disable_task_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response

# Serve static files (index.html, sketch.js, ws_logger.js, etc.)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Mount subfolder static/ at /static
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
app.mount("/configs", StaticFiles(directory=os.path.join(BASE_DIR, "configs")), name="configs")

# Serve your index.html at the root
@app.get("/")
async def get_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

# Serve your consent.html at the root
@app.get("/consent")
async def get_index():
    return FileResponse(os.path.join(BASE_DIR, "consent.html"))

@app.get("/favicon.ico")
async def favicon():
    return FileResponse(os.path.join(BASE_DIR, "static", "favicon.ico"))

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = datetime.now().isoformat()
    print(f"[{client_id}] Client connected")

    session_id = None
    participant_code = None

    try:
        while True:
            data = await websocket.receive_text()
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                print("Invalid event JSON")
                continue
            if not isinstance(obj, dict):
                continue

            event_type = obj.get("type")
            if event_type in ("set_session", "set_filename"):
                if session_id is None:
                    if event_type == "set_filename":
                        # Old clients send a filename. Allocate our own opaque ID.
                        session_id = f"session-{secrets.token_hex(16)}"
                    else:
                        key = obj.get("session_key")
                        if not isinstance(key, str) or not SESSION_KEY.fullmatch(key):
                            continue
                        code = obj.get("participant_code")
                        if isinstance(code, str) and PARTICIPANT_CODE.fullmatch(code):
                            participant_code = code.upper()
                        session_id = recording_id(key, participant_code)
                    print(f"[{client_id}] Logging recording {session_id}")
                continue

            if session_id is None:
                print("Received data before recording registration; ignoring")
                continue

            if event_type == "save_json":
                contents = obj.get("contents")
                if not isinstance(contents, str):
                    continue
                try:
                    snapshot = json.loads(contents)
                except json.JSONDecodeError:
                    print("Invalid snapshot JSON")
                    continue
                if not isinstance(snapshot, dict):
                    continue
                snapshot["recording_id"] = session_id
                if participant_code is not None:
                    snapshot["participant_code"] = participant_code
                json_file = LOG_DIR / f"{session_id}.json"
                json_file.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
                print(f"[{client_id}] Saved JSON to {json_file}")
                continue

            with (LOG_DIR / f"{session_id}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj) + "\n")

    except WebSocketDisconnect:
        print(f"[{client_id}] Client disconnected")

# ------------------------
# Run uvicorn programmatically
# ------------------------
if __name__ == "__main__":
    uvicorn.run(
        "server:app",            # module:attribute
        host=args.host,
        port=args.port,
        reload=not args.no_reload
    )
