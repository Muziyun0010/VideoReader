"""Thin adapters for mature upstream visual perception engines."""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path

import video_reader as vr


def _observation_path(directory, kind, settings):
    key=hashlib.sha256(json.dumps(settings,sort_keys=True,ensure_ascii=True).encode()).hexdigest()[:16]
    folder=directory/"observations"
    folder.mkdir(exist_ok=True)
    return folder/f"{kind}-{key}.json"


def _observation_hit(path):
    if path.is_file():
        try:
            result=vr.load_json(path)
            vr.cache.touch(path)
            return result
        except (OSError,ValueError):
            pass
    return None


def _persist(path, data):
    data["manifest"]=str(path)
    vr.write_json(path,data)
    vr.cache.touch_result(data)
    return data


def detect_scenes(source, start=0.0, end=None, cache_dir=None, cookiefile=None):
    """Adaptive shot boundaries from PySceneDetect; no semantic scene inference."""
    from importlib.metadata import version
    try:
        from scenedetect import detect, AdaptiveDetector
    except ImportError as exc:
        raise vr.VideoError("Missing optional PySceneDetect. Install scenedetect-headless, not a second OpenCV build.") from exc
    src, local, directory = vr.source_cache(source, vr.cache_root(cache_dir))
    meta = vr.metadata(src, local, directory, cookiefile)
    duration = meta.get("duration")
    if end is None:
        end = min(float(duration), start + 3600) if duration is not None else start + 3600
    if duration is not None:
        end = min(end, float(duration))
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end and end-start <= 3600):
        raise vr.VideoError("Choose a valid scene-scan window of at most one hour.")
    path=_observation_path(directory,"scenes",["adaptive-v1",float(start),float(end)])
    hit=_observation_hit(path)
    if hit is not None:
        return hit
    video = vr.acquire_media(src, local, directory, "video", cookiefile)
    scenes = detect(str(video), AdaptiveDetector(), start_time=float(start),
                    end_time=float(end), start_in_scene=True, show_progress=False)
    rows = [{"start": round(float(a.seconds), 6), "end": round(float(b.seconds), 6)}
            for a,b in scenes]
    for row in rows:
        row["sample_time"] = round((row["start"]+row["end"])/2, 6)
    return _persist(path,{"source": src, "kind":"scene", "method": "PySceneDetect AdaptiveDetector", "start": start,
            "end": end, "scenes": rows,
            "note": "Shot-change candidates; not semantic scene boundaries."})


def ocr_engine():
    try:
        import rapidocr
    except ImportError as exc:
        raise vr.VideoError("Missing optional RapidOCR. Install the documented vision dependencies.") from exc
    base = Path(rapidocr.__file__).parent / "models"
    # Tested bundled PP-OCRv6 small models. Explicit paths prevent implicit
    # model fetching or accidental selection of a different model.
    params = {"Det.model_path": str(base/"PP-OCRv6_det_small.onnx"),
              "Cls.model_path": str(base/"ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
              "Rec.model_path": str(base/"PP-OCRv6_rec_small.onnx")}
    if not all(Path(p).is_file() for p in params.values()):
        raise vr.VideoError("Bundled OCR weights missing. Install the documented RapidOCR version explicitly; no automatic model download.")
    from model_runtime import POOL,file_identity
    identity=file_identity(*params.values())
    return POOL.get("ocr",identity,"cpu",lambda:rapidocr.RapidOCR(params=params),
                    estimated=sum(s for _,s,_ in identity)*3)


def crop_bounds(roi, width, height):
    if roi is None:
        return 0,0,width,height
    if len(roi)!=4 or not all(math.isfinite(v) for v in roi):
        raise vr.VideoError("ROI must be normalized [x,y,width,height].")
    x,y,w,h=roi
    if not (0<=x<1 and 0<=y<1 and w>0 and h>0 and x+w<=1.000001 and y+h<=1.000001):
        raise vr.VideoError("ROI must lie inside the frame.")
    x0,y0=int(x*width),int(y*height)
    return x0,y0,min(width,max(x0+1,math.ceil((x+w)*width))),min(height,max(y0+1,math.ceil((y+h)*height)))


def read_ocr(source, times, cache_dir=None, roi=None, max_width=1280, cookiefile=None):
    if roi is not None:
        # Crop the decoded source pixels first. Do not run OCR on a resized
        # full frame or return outside-region image evidence.
        from motion_evidence import crop_frames
        frames=crop_frames(source,times,roi,cache_dir,max_width,cookiefile)["frames"]
    else:
        frames=vr.extract_frames(source,times,cache_dir,cookiefile=cookiefile,max_width=max_width)
    return read_ocr_frames(source,frames,cache_dir,roi)


def read_ocr_frames(source,frames,cache_dir=None,roi=None):
    """Read already selected decoded frames, preserving their exact timestamps."""
    import numpy as np
    import cv2
    src,_,directory=vr.source_cache(source,vr.cache_root(cache_dir))
    engine = None
    rows=[]
    manifests=[]
    for frame in frames:
        # Cache per actual image and region, not per batch or caller order.
        raw=Path(frame["path"]).read_bytes()
        path=_observation_path(directory,"ocr",["rapidocr-3.10.1-roi-v2" if roi is not None else "rapidocr-3.10.1",hashlib.sha256(raw).hexdigest(),
                    frame.get("actual_time"),frame.get("time") if frame.get("actual_time") is None else None,roi])
        hit=_observation_hit(path)
        if hit is not None:
            rows.append({**hit["frames"][0],**frame})
            manifests.append(str(path))
            continue
        if engine is None:
            engine=ocr_engine()
        pixels = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
        if pixels is None:
            raise vr.VideoError("Could not decode cached frame.")
        height,width=pixels.shape[:2]
        if roi is not None:
            x0,y0,x1,y1=frame["source_crop_pixels"]
            dw,dh=frame["source_display_size"]
        else:
            x0,y0,x1,y1=0,0,width,height
            dw,dh=width,height
        sx,sy=(x1-x0)/width,(y1-y0)/height
        result = engine(pixels)
        lines=[]
        if result.txts is not None and result.boxes is not None and result.scores is not None:
            for text,score,box in zip(result.txts,result.scores,result.boxes):
                lines.append({"text":str(text),"score":float(score),
                    "polygon_normalized":[[round((float(x)*sx+x0)/dw,6),round((float(y)*sy+y0)/dh,6)] for x,y in box]})
        row={**frame,"width":width,"height":height,"lines":lines}
        _persist(path,{"source":src,"kind":"ocr","method":"RapidOCR PP-OCRv6 small","roi":roi,"frames":[row]})
        manifests.append(str(path))
        rows.append(row)
    return {"source":src,"method":"RapidOCR PP-OCRv6 small",
            "manifests":manifests,
            "roi":roi,"frames":rows,
            "note":"OCR hypotheses, with polygon coordinates normalized to the full frame."}
