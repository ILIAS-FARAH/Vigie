"""Tableau de bord local de soutenance. Démarrage avec python dashboard.py."""
import argparse
import asyncio
import base64
import json
import logging
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import webbrowser

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

import config
from src.library import Conflict, SaveRequest, catalogue, save_session
from src.recording import Recording, analyze_video, export_bundle
from src.review_report import VideoReview, render_report


ROOT = config.BASE_DIR / "evaluation"
LIBRARY = config.DATA_DIR / "fay9"
previous_library = config.DATA_DIR / "vigie"
if previous_library.is_dir() and not LIBRARY.exists():
    LIBRARY = previous_library
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
camera_lock = asyncio.Lock()
storage = tempfile.TemporaryDirectory(prefix="fay9-", ignore_cleanup_errors=True)


def new_folder():
    folder = Path(storage.name) / uuid.uuid4().hex
    folder.mkdir()
    return folder


@app.get("/library")
def library(response: Response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    return catalogue(LIBRARY)


@app.put("/library/{identifier}")
def persist(identifier: uuid.UUID, payload: SaveRequest, request: Request):
    if request.headers.get("origin") != "http://" + request.headers["host"]:
        raise HTTPException(403)
    try:
        entry = save_session(LIBRARY, Path(storage.name), identifier, payload)
    except Conflict as exc:
        raise HTTPException(409, "Une autre fenêtre a modifié cette sauvegarde.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Session introuvable.") from exc
    except ValueError as exc:
        raise HTTPException(422, "Annotations ou session invalides.") from exc
    except OSError as exc:
        raise HTTPException(507, "Vérifiez l’espace disque et les droits d’écriture.") from exc
    return {"revision": entry.revision, "saved_at": entry.saved_at}


@app.get("/sessions/{identifier}/{name}")
def download(identifier: uuid.UUID, name: str):
    folder = LIBRARY / identifier.hex
    if not (folder / "library.json").is_file():
        folder = Path(storage.name) / identifier.hex
    if name not in ("video.mp4", "bilan.zip", "session.json") or not (folder / "session.json").is_file():
        raise HTTPException(404)
    path = export_bundle(folder) if name == "bilan.zip" else folder / name
    return FileResponse(path, headers={"Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin"})


def analyze_uploaded(source: Path):
    complete = False
    try:
        for update in analyze_video(source, source.parent):
            line = json.dumps(update, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            complete = "clip" in update
            yield line + "\n"
    except (OSError, ValueError, RuntimeError, cv2.error):
        logging.warning("Import vidéo impossible ou interrompu.")
        yield json.dumps({"error": "Vidéo illisible ou format incompatible. Essayez un fichier MP4 ou AVI."}) + "\n"
    finally:
        source.unlink(missing_ok=True)
        if not complete:
            shutil.rmtree(source.parent, ignore_errors=True)


@app.post("/analyse")
async def upload(request: Request):
    if request.headers.get("origin") != "http://" + request.headers["host"]:
        raise HTTPException(403)
    source = new_folder() / "source"
    try:
        with source.open("wb") as f:
            async for chunk in request.stream():
                if chunk:
                    await asyncio.to_thread(f.write, chunk)
    except BaseException:
        shutil.rmtree(source.parent, ignore_errors=True)
        raise
    return StreamingResponse(analyze_uploaded(source), media_type="application/x-ndjson")


@app.get("/")
@app.get("/index.html")
def index():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/videos/{name}")
def movie(name: str):
    if Path(name).name != name or not name.endswith(".mp4"):
        raise HTTPException(404)
    file = ROOT / "videos" / name
    if not file.is_file():
        raise HTTPException(404)
    return FileResponse(file)


@app.post("/rapport/annotations.pdf")
def review_report(request: Request, videos: list[VideoReview]):
    if request.headers.get("origin") != "http://" + request.headers["host"]:
        raise HTTPException(403)
    try:
        content = render_report(videos)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(content, media_type="application/pdf", headers={
        "Content-Disposition": 'attachment; filename="Fay9-evaluation-annotations.pdf"',
        "Cache-Control": "no-store",
    })


@app.get("/output/pdf/Evaluation_somnolence.pdf")
def report():
    return FileResponse(config.BASE_DIR / "output/pdf/Evaluation_somnolence.pdf")


@app.get("/comparaison_n2/avant_apres.csv")
def scores():
    return FileResponse(ROOT / "comparaison_n2/avant_apres.csv", filename="avant_apres.csv")


@app.get("/07_matrices_n2.png")
def matrix():
    return FileResponse(ROOT / "07_matrices_n2.png")


class Camera:
    def __init__(self):
        self.cap = None
        self.recording = None
        self.folder = new_folder()
        self.start = None
        self.previous = None
        self.fps = 0

    def read(self, command: str) -> dict:
        if self.cap is None:
            self.cap = cv2.VideoCapture(config.WEBCAM_INDEX)
            if not self.cap.isOpened():
                raise RuntimeError("Caméra indisponible. Fermez les autres applications vidéo.")
            self.recording = Recording(self.folder)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Lecture de la webcam interrompue.")
        now = time.monotonic()
        self.start = self.start or now
        if self.previous:
            current = 1 / max(now - self.previous, .001)
            self.fps = .85 * self.fps + .15 * current if self.fps else current
        self.previous = now
        t = int((now - self.start) * 1000)
        if config.MIRROR_WEBCAM:
            frame = cv2.flip(frame, 1)
        m, values = self.recording.add(frame, t, reset=command == "reset")
        if m.detected:
            self.recording.detector.draw_landmarks(frame, m)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError("Échec de l’encodage de l’image.")
        return dict(image=base64.b64encode(encoded).decode("ascii"), fps=round(self.fps, 1), **values)

    def finish(self):
        if self.recording is None:
            raise ValueError("La caméra n’a pas encore transmis d’image.")
        return self.recording.finish()

    def close(self):
        if self.cap is not None:
            self.cap.release()
        if self.recording is not None:
            self.recording.close()
        if not (self.folder / "session.json").exists():
            shutil.rmtree(self.folder, ignore_errors=True)


@app.websocket("/camera")
async def live(socket: WebSocket):
    if socket.headers.get("origin") != "http://" + socket.headers["host"]:
        await socket.close(code=1008)
        return
    await socket.accept()
    # Windows peut mettre quelques secondes à libérer le périphérique après Arrêter.
    try:
        await asyncio.wait_for(camera_lock.acquire(), timeout=4)
    except TimeoutError:
        await socket.send_json({"error": "Webcam déjà utilisée dans une autre fenêtre."})
        await socket.close()
        return
    try:
        camera = Camera()
        loop = asyncio.get_running_loop()
        # Capture et MediaPipe restent sur le même fil. Une seule image en vol.
        with ThreadPoolExecutor(max_workers=1) as worker:
            try:
                while True:
                    command = await asyncio.wait_for(socket.receive_text(), timeout=10)
                    if command == "stop":
                        clip = await loop.run_in_executor(worker, camera.finish)
                        await socket.send_json({"clip": clip})
                        await socket.close()
                        return
                    if command not in ("frame", "reset"):
                        break
                    frame = await loop.run_in_executor(worker, camera.read, command)
                    await socket.send_json(frame)
            except (WebSocketDisconnect, TimeoutError):
                return
            except (RuntimeError, OSError, ValueError, cv2.error) as exc:
                if socket.client_state.name == "CONNECTED":
                    await socket.send_json({"error": str(exc)})
            finally:
                await loop.run_in_executor(worker, camera.close)
    finally:
        camera_lock.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not (ROOT / "index.html").is_file():
        from demo import main
        main()
    if not args.no_browser:
        from threading import Timer
        Timer(1, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
