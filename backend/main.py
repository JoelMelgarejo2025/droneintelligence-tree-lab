from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import rasterio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".data" / "sessions"
STATIC = ROOT / "static"
SAMPLES = ROOT / "sample_data"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_PREVIEW_EDGE = 2200
DATA.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Tree Lab", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_detector = None


def prepare_orthophoto(raster_path: Path, folder: Path, session_id: str, filename: str):
    with rasterio.open(raster_path) as src:
        if not src.crs:
            raise HTTPException(422, "La ortofoto no tiene sistema de coordenadas (CRS).")
        if src.count < 3:
            raise HTTPException(422, "Se necesitan al menos 3 bandas RGB.")
        scale = min(1.0, MAX_PREVIEW_EDGE / max(src.width, src.height))
        width, height = max(1, round(src.width * scale)), max(1, round(src.height * scale))
        rgb = src.read(indexes=[1, 2, 3], out_shape=(3, height, width), resampling=Resampling.bilinear)
        if rgb.dtype != np.uint8:
            stretched = np.zeros(rgb.shape, dtype=np.uint8)
            for band in range(3):
                raw = rgb[band].astype(np.float32)
                valid = raw[np.isfinite(raw)]
                low, high = np.percentile(valid, (2, 98)) if valid.size else (0, 1)
                stretched[band] = np.clip((raw - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
            rgb = stretched
        preview_transform, out_width, out_height = calculate_default_transform(
            src.crs, "EPSG:4326", width, height, *src.bounds
        )
        factor = min(1.0, MAX_PREVIEW_EDGE / max(out_width, out_height))
        small_width, small_height = max(1, round(out_width * factor)), max(1, round(out_height * factor))
        from affine import Affine
        preview_transform *= Affine.scale(out_width / small_width, out_height / small_height)
        preview = np.zeros((3, small_height, small_width), dtype=np.uint8)
        source_transform = src.transform * rasterio.Affine.scale(src.width / width, src.height / height)
        for band in range(3):
            reproject(rgb[band], preview[band], src_transform=source_transform, src_crs=src.crs,
                      dst_transform=preview_transform, dst_crs="EPSG:4326", resampling=Resampling.bilinear)
        alpha = np.where(np.any(preview > 3, axis=0), 255, 0).astype(np.uint8)
        rgba = np.dstack([np.moveaxis(preview, 0, -1), alpha])
        Image.fromarray(rgba, "RGBA").save(folder / "preview.png", optimize=True)
        west, south, east, north = rasterio.transform.array_bounds(small_height, small_width, preview_transform)
        return {"id": session_id, "filename": filename, "width": src.width, "height": src.height,
                "crs": src.crs.to_string(), "bounds": [south, west, north, east],
                "preview": f"/api/sessions/{session_id}/preview.png"}


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/samples")
def list_samples():
    labels = {
        "Colombia.tif": "Colombia",
        "Chile.tif": "Chile",
        "Estados_Unidos.tif": "Estados Unidos",
        "Reino_Unido.tif": "Reino Unido",
        "Dinamarca.tif": "Dinamarca",
        "Nigeria.tif": "Nigeria",
    }
    return [{"name": path.name, "label": labels.get(path.name, path.name)}
            for path in sorted(SAMPLES.glob("*.tif"))]


@app.post("/api/samples/{sample_name}")
def load_sample(sample_name: str):
    source = SAMPLES / Path(sample_name).name
    if Path(sample_name).name != sample_name or not source.is_file():
        raise HTTPException(404, "No se encontró esa ortofoto de prueba.")
    session_id = uuid.uuid4().hex
    folder = DATA / session_id
    folder.mkdir(parents=True)
    target = folder / "orthophoto.tif"
    try:
        shutil.copyfile(source, target)
        return prepare_orthophoto(target, folder, session_id, sample_name)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, f"No se pudo preparar la ortofoto: {exc}") from exc


@app.post("/api/orthophotos")
async def upload_orthophoto(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".tif", ".tiff"}:
        raise HTTPException(400, "Selecciona un GeoTIFF (.tif o .tiff).")
    session_id = uuid.uuid4().hex
    folder = DATA / session_id
    folder.mkdir(parents=True)
    raster_path = folder / f"orthophoto{suffix}"
    size = 0
    try:
        with raster_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "El archivo supera el límite de 512 MB.")
                out.write(chunk)
        info = prepare_orthophoto(raster_path, folder, session_id, Path(file.filename or "ortofoto.tif").name)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, f"No se pudo leer la ortofoto: {exc}") from exc
    finally:
        await file.close()
    return info


@app.get("/api/sessions/{session_id}/preview.png")
def get_preview(session_id: str):
    path = DATA / session_id / "preview.png"
    if not path.is_file():
        raise HTTPException(404, "No se encontró la previsualización.")
    return FileResponse(path, media_type="image/png")


@app.post("/api/sessions/{session_id}/detect")
def detect_trees(session_id: str):
    global _detector
    folder = DATA / session_id
    files = list(folder.glob("orthophoto.tif")) + list(folder.glob("orthophoto.tiff"))
    if not files:
        raise HTTPException(404, "Carga primero una ortofoto.")
    try:
        from deepforest import main
        if _detector is None:
            _detector = main.deepforest()
            _detector.load_model(model_name="weecology/deepforest-tree", revision="main")
        predictions = _detector.predict_tile(path=str(files[0]), patch_size=400, patch_overlap=0.25)
        features = []
        with rasterio.open(files[0]) as src:
            from pyproj import Transformer
            transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            for _, row in predictions.iterrows():
                xmin, ymin, xmax, ymax = (float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                pixels = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]
                coords = []
                for col, row_px in pixels:
                    x, y = rasterio.transform.xy(src.transform, row_px, col, offset="ul")
                    coords.append(list(transformer.transform(x, y)))
                features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [coords]},
                                 "properties": {"score": round(float(row.get("score", 0)), 4), "label": "tree"}})
        return {"type": "FeatureCollection", "features": features, "count": len(features)}
    except Exception as exc:
        raise HTTPException(500, f"La detección falló: {exc}") from exc

