"""Portable, local-first video reading. No LLM summaries or implicit model downloads."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
import cache_policy as cache


class VideoError(Exception):
    pass


def cache_root(value=None):
    return Path(value or os.environ.get("VIDEO_READER_CACHE") or
                Path(__file__).resolve().parent / ".video-cache").expanduser().resolve()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_info(source):
    if re.fullmatch(r"BV[0-9A-Za-z]{10}", source):
        source = "https://www.bilibili.com/video/" + source + "/"
    p = Path(source).expanduser()
    if p.is_file():
        p = p.resolve()
        stat = p.stat()
        return str(p), True, f"{p}:{stat.st_size}:{stat.st_mtime_ns}"
    u = urlsplit(source)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        raise VideoError("Provide a BV identifier, an HTTP(S) URL, or an existing local media file.")
    return source, False, source


def source_cache(source, root):
    normalized, local, identity = source_info(source)
    directory = cache.create_entry(root, normalized, local, identity)
    return normalized, local, directory


class Logger:
    def debug(self, message):
        pass
    def warning(self, message):
        print(message, file=sys.stderr)
    def error(self, message):
        print(message, file=sys.stderr)


def downloader_options(cookiefile=None, source=None):
    options = dict(quiet=True, noprogress=True, noplaylist=True, socket_timeout=25,
                   retries=2, fragment_retries=2, logger=Logger(),
                   enable_file_urls=False, cachedir=False)
    # Explicitly bypass inherited OS/environment proxies for Bilibili, including
    # requests to its media CDN and subtitle hosts in the same yt-dlp session.
    host = (urlsplit(source).hostname or "").lower().rstrip(".") if source else ""
    if (source and re.fullmatch(r"BV[0-9A-Za-z]{10}", source)) or any(
            host == domain or host.endswith("." + domain)
            for domain in ("bilibili.com", "b23.tv", "bilivideo.com", "bilivideo.cn", "hdslb.com")):
        options["proxy"] = ""
    if cookiefile:
        options["cookiefile"] = str(Path(cookiefile).expanduser().resolve())
    return options


def require_module(name, package):
    try:
        return __import__(name)
    except ImportError as e:
        raise VideoError(f"Missing optional dependency: {package}. Install it only if needed.") from e


def metadata(source, local, directory, cookiefile=None, refresh=False):
    path = directory / "metadata.json"
    if path.exists() and not refresh:
        cache.touch(path)
        cached=load_json(path)
        if not local or cached.get("clock_metadata_version")==1:
            return cached
    if local:
        result = {"source": source, "title": Path(source).stem, "local": True}
        try:
            import av
            with av.open(source) as media:
                result["has_audio"]=bool(media.streams.audio)
                result["has_video"]=any(not bool(getattr(s.disposition,"attached_pic",0)&s.disposition)
                                        for s in media.streams.video)
                if media.duration is not None:
                    result["duration"]=float(media.duration/av.time_base)
            from audio_clock import local_duration
            duration=local_duration(source,result.get("duration"))
            if duration is not None:
                result["duration"]=duration
            result["clock_metadata_version"]=1
        except (ImportError, OSError, ValueError):
            pass
        probe = shutil.which("ffprobe")
        if probe and "duration" not in result:
            try:
                out = subprocess.check_output([probe, "-v", "error", "-show_entries",
                    "format=duration", "-of", "json", source], stderr=subprocess.DEVNULL)
                result["duration"] = float(json.loads(out)["format"]["duration"])
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                pass
    else:
        yt = require_module("yt_dlp", "yt-dlp")
        with yt.YoutubeDL(downloader_options(cookiefile, source)) as ydl:
            info = ydl.extract_info(source, download=False)
        if not info or info.get("_type") in ("playlist", "multi_video"):
            raise VideoError("Select an individual video or episode, not a playlist.")
        result = {k: info.get(k) for k in ("id", "title", "duration", "uploader", "extractor_key")}
        result.update(source=source, local=False, subtitles=list(info.get("subtitles") or {}),
                      automatic_captions=list(info.get("automatic_captions") or {}))
        formats=info.get("formats") or [info]
        for modality,key in (("audio","acodec"),("video","vcodec")):
            known=[f.get(key) for f in formats if f.get(key) is not None]
            if known:
                result["has_"+modality]=any(x not in ("none","images") for x in known)
    write_json(path, result)
    cache.touch(path)
    return result


TIME = r"(?:\d+:)?\d{1,2}:\d{2}[.,]\d{1,3}"
TIMELINE = re.compile(r"^\s*(" + TIME + r")\s*-->\s*(" + TIME + r")")


def seconds(value):
    parts = value.replace(",", ".").split(":")
    result = 0.0
    for part in parts:
        result = result * 60 + float(part)
    return result


def clean_caption(text):
    # Preserve spoken content, remove markup and cue-control tags.
    return html.unescape(re.sub(r"<[^>]*>", "", text)).strip()


def parse_subtitles(raw, ext):
    text = raw.decode("utf-8-sig", errors="replace")
    segments = []
    if ext in ("json3", "json"):
        data = json.loads(text)
        if "body" in data:
            for cue in data["body"]:
                segments.append(dict(start=float(cue["from"]), end=float(cue["to"]),
                                     text=clean_caption(cue["content"])))
        else:
            for cue in data.get("events", []):
                if not cue.get("segs"):
                    continue
                start = cue.get("tStartMs", 0) / 1000
                end = start + cue.get("dDurationMs", 0) / 1000
                segments.append(dict(start=start, end=end,
                    text="".join(s.get("utf8", "") for s in cue["segs"]).strip()))
    elif ext in ("vtt", "srt"):
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            match = TIMELINE.match(lines[i])
            i += 1
            if not match:
                continue
            body = []
            while i < len(lines) and lines[i].strip() and not TIMELINE.match(lines[i]):
                body.append(lines[i])
                i += 1
            segments.append(dict(start=seconds(match[1]), end=seconds(match[2]),
                                 text=clean_caption("\n".join(body))))
    return [s for s in segments if s["text"] and s["end"] >= s["start"]]


def language_match(code, desired):
    code = code.lower().replace("_", "-")
    desired = desired.lower().replace("_", "-")
    return code == desired or code.split("-")[0] == desired.split("-")[0]


def subtitle_candidates(info, language):
    supported = {"vtt": 0, "srt": 1, "json3": 2, "json": 3}
    candidates = []
    for kind, tracks in (("subtitles", info.get("subtitles") or {}),
                         ("automatic_captions", info.get("automatic_captions") or {})):
        for lang, entries in tracks.items():
            if lang.lower() in ("danmaku", "live_chat", "comments"):
                continue
            if language and not language_match(lang, language):
                continue
            # YouTube labels its original automatic track with -orig.
            # Do not choose automatic translations in preference to the original.
            if kind == "automatic_captions" and any(k.endswith("-orig") for k in tracks):
                if not lang.endswith("-orig"):
                    continue
            for entry in entries:
                ext = entry.get("ext", "").lower()
                if ext in supported and (entry.get("url") or entry.get("data")):
                    rank = (0 if kind == "subtitles" else 1, 0 if lang.endswith("-orig") else 1, supported[ext])
                    candidates.append((rank, kind, lang, ext, entry))
    return sorted(candidates, key=lambda x: x[0])


def get_captions(source, directory, language, cookiefile=None):
    yt = require_module("yt_dlp", "yt-dlp")
    from yt_dlp.networking import Request
    with yt.YoutubeDL(downloader_options(cookiefile, source)) as ydl:
        info = ydl.extract_info(source, download=False)
        if not info or info.get("_type") in ("playlist", "multi_video"):
            raise VideoError("Select an individual video.")
        for _, kind, lang, ext, entry in subtitle_candidates(info, language):
            try:
                if entry.get("data") is not None:
                    raw = entry["data"].encode("utf-8") if isinstance(entry["data"], str) else entry["data"]
                else:
                    headers = {**(info.get("http_headers") or {}), **(entry.get("http_headers") or {})}
                    with ydl.urlopen(Request(entry["url"], headers=headers)) as response:
                        raw = response.read(32 * 1024 * 1024 + 1)
                    if len(raw) > 32 * 1024 * 1024:
                        raise VideoError("Subtitle exceeds 32 MiB.")
                segments = parse_subtitles(raw, ext)
                if segments:
                    raw_path = directory / f"captions.{ext}"
                    raw_path.write_bytes(raw)
                    return segments, {"method": kind, "language": lang, "raw_subtitles": str(raw_path)}
            except Exception as e:
                print(f"Could not read {lang} {ext} captions: {type(e).__name__}", file=sys.stderr)
    return None


def acquire_media(source, local, directory, kind, cookiefile=None):
    if local:
        return Path(source)
    from audio_clock import existing_media
    existing=existing_media(source,local,directory,kind)
    if existing is not None:
        cache.touch(existing)
        return existing
    yt = require_module("yt_dlp", "yt-dlp")
    fmt = "bestaudio/best" if kind == "audio" else "bestvideo[height<=1080]/best[height<=1080]/bestvideo/best"
    options = downloader_options(cookiefile, source)
    options.update(format=fmt, outtmpl=str(directory / (kind + ".%(ext)s")), continuedl=True,
                   over_writes=False)
    with yt.YoutubeDL(options) as ydl:
        info = ydl.extract_info(source, download=True)
        if not info or info.get("_type") in ("playlist", "multi_video"):
            raise VideoError("Select an individual video.")
        files = info.get("requested_downloads") or [info]
        for f in files:
            candidate = f.get("filepath") or f.get("_filename") or ydl.prepare_filename(f)
            p = Path(candidate)
            if p.is_file():
                cache.touch(p)
                return p
    raise VideoError("Media download did not produce a readable file.")


def is_faster_model_dir(path):
    path = Path(path)
    return (path / "model.bin").is_file() and (path / "config.json").is_file() and (
        path / "tokenizer.json").is_file() and any((path / name).is_file()
        for name in ("vocabulary.txt", "vocabulary.json"))


def cached_models():
    models = []
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if "whisper" not in repo.repo_id.lower():
                continue
            for rev in repo.revisions:
                path = rev.snapshot_path
                if is_faster_model_dir(path):
                    models.append(("faster", repo.repo_id, str(path)))
    except Exception:
        pass
    roots = {Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "whisper"}
    if os.environ.get("USERPROFILE"):
        roots.add(Path(os.environ["USERPROFILE"]) / ".cache" / "whisper")
    for root in roots:
        for path in root.glob("*.pt"):
            models.append(("whisper", path.stem, str(path)))
    # Optional local model directories are portable and never bundled into the source.
    model_roots = [Path(__file__).resolve().parent / "models"]
    model_roots.extend(Path(x).expanduser() for x in
                       os.environ.get("VIDEO_READER_MODEL_DIRS", "").split(os.pathsep) if x)
    for root in model_roots:
        for path in [root, *root.glob("*")]:
            if is_faster_model_dir(path):
                models.append(("faster", path.name, str(path.resolve())))
            elif path.is_file() and path.suffix.lower() == ".pt":
                models.append(("whisper", path.stem, str(path.resolve())))
    return sorted(models, key=lambda x: (x[0] != "faster", x[1]))


def configured_model(model=None):
    model = model or os.environ.get("VIDEO_READER_MODEL")
    if model:
        return model
    config = Path(__file__).resolve().parent / "video_reader.local.json"
    if config.is_file():
        model = load_json(config).get("model")
        if model is not None and not isinstance(model, str):
            raise VideoError("Local model configuration must be a string.")
        return model or None
    return None


def select_model(model=None, backend="auto"):
    model = configured_model(model)
    if model:
        p = Path(model).expanduser()
        if p.is_file() and p.suffix.lower() == ".pt" and backend in ("auto", "whisper"):
            return "whisper", str(p.resolve())
        if p.is_dir() and is_faster_model_dir(p) and backend in ("auto", "faster"):
            return "faster", str(p.resolve())
    found = [m for m in cached_models() if backend in ("auto", m[0])]
    if model:
        found = [m for m in found if m[1] == model or m[1].split("/")[-1] == "faster-whisper-" + model]
    else:
        # Default to multilingual weights when both English-only and multilingual variants exist.
        multilingual = [m for m in found if not m[1].lower().endswith(".en")]
        if multilingual:
            found = multilingual
    if not found:
        raise VideoError("No compatible cached Whisper model. Pass --model /path/to/model or prepare a model explicitly. See README; weights are never downloaded automatically.")
    return found[0][0], found[0][2]


def transcribe(media, model=None, backend="auto", device="auto", language=None, word_timestamps=False):
    from model_runtime import POOL, file_identity, GIB
    engine, weights = select_model(model, backend)
    lang = language.lower().split("-")[0] if language else None
    weight_path=Path(weights)
    files=[weight_path] if weight_path.is_file() else [
        weight_path/n for n in ("model.bin","config.json","tokenizer.json",
                                  "vocabulary.json","vocabulary.txt","preprocessor_config.json")]
    identity=file_identity(*files)
    estimated=int(sum(s for _,s,_ in identity)*1.15)
    if engine == "faster":
        require_module("faster_whisper", "faster-whisper")
        from faster_whisper import WhisperModel
        import ctranslate2
        has_cuda = ctranslate2.get_cuda_device_count() > 0 if device == "auto" else False
        devices = ["cuda", "cpu"] if has_cuda else ["cpu"] if device == "auto" else [device]
        for target in devices:
            m=None
            try:
                compute="float16" if target=="cuda" else "int8"
                m=POOL.get("whisper",(engine,weights,target,compute,identity),target,
                    lambda: WhisperModel(weights,device=target,compute_type=compute,local_files_only=True),
                    estimated=estimated,workspace=GIB,
                    park=lambda m:m.model.unload_model(to_cpu=True),
                    restore=lambda m:m.model.load_model())
                items, info = m.transcribe(str(media), language=lang, vad_filter=True, beam_size=5,
                                           word_timestamps=word_timestamps)
                segments = []
                for s in items:
                    if not s.text.strip():
                        continue
                    row = dict(start=s.start, end=s.end, text=s.text.strip(),
                               avg_logprob=s.avg_logprob, no_speech_prob=s.no_speech_prob)
                    if word_timestamps:
                        row["words"] = [dict(start=w.start, end=w.end, text=w.word, probability=w.probability)
                                        for w in (s.words or [])]
                    segments.append(row)
                return segments, {"method": "faster-whisper", "language": info.language, "model": weights,
                                  "device": target, "word_timestamps": word_timestamps}
            except Exception as e:
                if target == devices[-1]:
                    raise
                m=None
                POOL.discard("whisper","cuda")
                print(f"CUDA transcription failed ({type(e).__name__}); retrying on CPU.", file=sys.stderr)
    else:
        whisper = require_module("whisper", "openai-whisper")
        import torch
        target = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        # Loading an explicit .pt path prevents implicit downloads.
        m=POOL.get("whisper",(engine,weights,target,identity),target,
                   lambda:whisper.load_model(weights,device=target),
                   estimated=estimated,workspace=GIB)
        result = m.transcribe(str(media), language=lang, fp16=target == "cuda",
                              word_timestamps=word_timestamps)
        rows = []
        for s in result["segments"]:
            if not s["text"].strip():
                continue
            row = dict(start=s["start"], end=s["end"], text=s["text"].strip(),
                       avg_logprob=s.get("avg_logprob"), no_speech_prob=s.get("no_speech_prob"))
            if word_timestamps:
                row["words"] = [dict(start=w["start"], end=w["end"], text=w["word"],
                                     probability=w.get("probability")) for w in s.get("words", [])]
            rows.append(row)
        return rows, {"method": "openai-whisper", "language": result.get("language"),
                      "model": weights, "device": target, "word_timestamps": word_timestamps}


def timestamp(t):
    millis = int(round(t * 1000))
    h, rem = divmod(millis, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def read_video(source, cache_dir=None, language=None, model=None, backend="auto",
               device="auto", force_asr=False, cookiefile=None, refresh=False, word_timestamps=False):
    model = configured_model(model)
    src, local, directory = source_cache(source, cache_root(cache_dir))
    meta = metadata(src, local, directory, cookiefile, refresh)
    settings = [language, model, backend, device, force_asr,"pts-audio-v1"]
    if word_timestamps:
        settings.append("word-timestamps-v1")
    key = hashlib.sha256(json.dumps(settings, ensure_ascii=False).encode()).hexdigest()[:16]
    output = directory / ("transcript-" + key)
    output.mkdir(exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists() and not refresh:
        cached = load_json(manifest)
        if Path(cached["segments"]).is_file() and Path(cached["transcript"]).is_file():
            cache.touch_result(cached)
            return cached
    captions = None
    if not local and not force_asr and not word_timestamps:
        captions = get_captions(src, output, language, cookiefile)
    if captions is None:
        # Check model availability before spending bandwidth on an audio download.
        select_model(model, backend)
        from audio_clock import full_audio
        audio,timing = full_audio(src,local,directory,cookiefile)
        segments, details = transcribe(audio, model, backend, device, language, word_timestamps)
        details["audio_timing"]=timing
    else:
        segments, details = captions
    segment_path = output / "segments.json"
    text_path = output / "transcript.txt"
    write_json(segment_path, segments)
    text_path.write_text("\n".join(f"[{timestamp(s['start'])} - {timestamp(s['end'])}] {s['text']}" for s in segments) + "\n",
                         encoding="utf-8")
    result = dict(meta, **details, segments=str(segment_path), transcript=str(text_path),
                  manifest=str(manifest), segment_count=len(segments), cache_directory=str(directory))
    write_json(manifest, result)
    cache.touch_result(result)
    return result


def extract_frames(source, times, cache_dir=None, ffmpeg=None, cookiefile=None, max_width=1280, backend="auto"):
    if not 1 <= len(times) <= 24 or any(not 0 <= t < 7 * 86400 for t in times):
        raise VideoError("Provide 1–24 nonnegative timestamps under seven days.")
    if not 160 <= max_width <= 1920:
        raise VideoError("Width must be between 160 and 1920 pixels.")
    import frame_decode as decoder
    if backend not in ("auto", "pyav", "ffmpeg"):
        raise VideoError("Choose frame backend auto, pyav, or ffmpeg.")
    if ffmpeg and backend == "pyav":
        raise VideoError("--ffmpeg conflicts with the explicit pyav backend.")
    if ffmpeg:
        backend = "ffmpeg"
    use_av = backend == "pyav" or (backend == "auto" and decoder.has_pyav())
    src, local, directory = source_cache(source, cache_root(cache_dir))
    frame_dir = directory / "frames"
    frame_dir.mkdir(exist_ok=True)
    requests = [(t, int(round(t*1000))) for t in times]
    paths = {ms: frame_dir / f"{ms:012d}-{max_width}.jpg" for _,ms in requests}
    records = {}
    pending = {}
    for ms,path in paths.items():
        record = decoder.cached(path, ms, require_pts=use_av,
                                backend=backend if backend != "auto" else None)
        if record is None:
            pending[ms] = path
        else:
            records[ms] = record
    if pending:
        metadata(src, local, directory, cookiefile)
        media = acquire_media(src, local, directory, "video", cookiefile)
        if use_av:
            try:
                records.update(decoder.decode_pyav(media, pending, max_width))
            except Exception as exc:
                if backend == "pyav":
                    raise VideoError(f"PyAV frame extraction failed: {exc}") from exc
                print(f"PyAV frame extraction incomplete; trying FFmpeg for remaining frames: {exc}", file=sys.stderr)
        missing = {ms:path for ms,path in pending.items() if ms not in records}
        if missing:
            executable = ffmpeg or shutil.which("ffmpeg")
            if not executable:
                raise VideoError("FFmpeg fallback unavailable. Install PyAV/Pillow or supply FFmpeg.")
            records.update(decoder.decode_ffmpeg(media, missing, max_width, executable))
    result = []
    for t,ms in requests:
        path = paths[ms]
        record = records[ms]
        cache.touch(path)
        if decoder.sidecar(path).is_file():
            cache.touch(decoder.sidecar(path))
        actual = record.get("actual_time")
        result.append({"time": t, "requested_time": t, "path": str(path),
                       **{k:v for k,v in record.items() if k not in ("schema","image_sha256")},
                       "offset_seconds": round(actual-t, 9) if actual is not None else None})
    return result


def segment_range(path, start=0, end=None):
    if start < 0 or (end is not None and end < start):
        raise VideoError("Invalid time range.")
    cache.touch(path)
    return [s for s in load_json(Path(path)) if s["end"] >= start and (end is None or s["start"] <= end)]


def doctor():
    from importlib.util import find_spec
    from importlib.metadata import version, PackageNotFoundError
    import sam_tracking
    import audio_sources
    import semantic_retrieval
    import temporal_evidence
    from media_evidence import sherpa_paths
    from sensory_window import tagger_paths
    sam2_path = sam_tracking.model_path()
    distributions = {}
    for name in ("rapidocr", "scenedetect", "scenedetect-headless", "opencv-python",
                 "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless",
                 "onnxruntime", "onnxruntime-gpu"):
        try:
            distributions[name] = version(name)
        except PackageNotFoundError:
            pass
    warnings = []
    if sum(name.startswith("opencv-") for name in distributions) > 1:
        warnings.append("Multiple OpenCV distributions share cv2. Keep one compatible distribution; prefer headless for VideoReader.")
    packages={n:find_spec(n) is not None for n in (
        "yt_dlp","faster_whisper","whisper","mcp","rapidocr","scenedetect","cv2",
        "onnxruntime","librosa","sherpa_onnx","av","PIL","torch","transformers",
        "numpy","scipy","soundfile","matplotlib","tokenizers","asteroid","torchaudio","huggingface_hub")}
    semantic=semantic_retrieval.available()
    separation=audio_sources.available()
    ffmpeg=shutil.which("ffmpeg")
    names={"yt_dlp":"yt-dlp","PIL":"Pillow","cv2":"opencv-python-headless",
           "sherpa_onnx":"sherpa-onnx","faster_whisper":"faster-whisper",
           "whisper":"openai-whisper","scenedetect":"scenedetect-headless==0.7.4",
           "rapidocr":"rapidocr==3.10.1"}
    def feature(required,weights=None,need_weights=False,needs_ffmpeg=False,optional=True):
        missing=[n for n in required if not packages[n]]
        absent=need_weights and not weights
        system=["ffmpeg"] if needs_ffmpeg and not ffmpeg else []
        return {"status":"ready" if not(missing or absent or system) else "needs_setup",
                "optional":optional,"missing_packages":[names.get(n,n.replace("_","-")) for n in missing],
                "missing_system_tools":system,
                **({"local_weights":weights,"weights_missing":absent} if need_weights else {})}
    try:
        engine,asr_path=select_model()
    except (VideoError,OSError,ValueError):
        engine,asr_path=("whisper" if packages["whisper"] and not packages["faster_whisper"] else "faster"),None
    asr_packages=["faster_whisper"] if engine=="faster" else ["whisper","torch"]
    vision=["av","PIL","numpy","cv2"]
    pcm=["av","numpy","scipy"]
    diar=list(sherpa_paths())
    tagger=list(tagger_paths())
    def existing(paths):
        return [str(p) for p in paths] if all(p.is_file() and p.stat().st_size for p in paths) else None
    ocr_weights=None
    if packages["rapidocr"]:
        spec=find_spec("rapidocr")
        if spec and spec.origin:
            base=Path(spec.origin).parent/"models"
            ocr_weights=existing([base/"PP-OCRv6_det_small.onnx",
                base/"ch_ppocr_mobile_v2.0_cls_mobile.onnx",base/"PP-OCRv6_rec_small.onnx"])
    capabilities={
        "online_media":feature(["yt_dlp"],optional=False),
        "frame_decoding":feature(["av","PIL"],optional=False),
        "visual_observation":feature(vision,optional=False),
        "audio_observation":feature(pcm,optional=False),
        "mcp_server":feature(["mcp"]),
        "speech_recognition":feature(
            asr_packages,
            asr_path,True,needs_ffmpeg=engine=="whisper"),
        "ocr":feature(vision+["rapidocr","onnxruntime"],ocr_weights,True),
        "shot_detection":feature(["scenedetect","cv2"]),
        "temporal_structure":feature(vision+["scipy"]),
        "object_tracking":feature(vision+["torch","transformers"],str(sam2_path) if sam2_path else None,True),
        "sound_classification":feature(pcm+["sherpa_onnx"],existing(tagger),True,needs_ffmpeg=True),
        "speaker_diarization":feature(pcm+["sherpa_onnx"],existing(diar),True,needs_ffmpeg=True),
        "voice_detail":feature(list(dict.fromkeys(pcm+asr_packages+["faster_whisper","librosa","soundfile"])),
                              asr_path,True,needs_ffmpeg=True),
        "text_search":feature(["numpy","onnxruntime","tokenizers"],semantic["text"],True),
        "image_search":feature(["torch","transformers","PIL","numpy"],semantic["image"],True),
        "sound_search":feature(pcm+["onnxruntime","transformers","tokenizers"],semantic["audio"],True),
        "clip_search":feature(vision+["torch","transformers"],str(p) if (p:=temporal_evidence.model_path()) else None,True),
        "overlapping_voice_separation":feature(pcm+["soundfile","matplotlib","torch","asteroid"],
                                              separation["overlap"],True),
        "vocal_background_separation":feature(pcm+["soundfile","matplotlib","sherpa_onnx"],
                                             separation["vocals_background"],True),
    }
    from sam_audio_backend import availability as sam_audio_availability
    capabilities["prompted_audio_separation"]=sam_audio_availability()
    capabilities["video_browsing"]={"status":"ready","optional":True,
        "missing_packages":[],"note":"Public Bilibili browsing; network or site availability is not checked by doctor."}
    browser_missing=[n for n in ("playwright","psutil") if find_spec(n) is None]
    capabilities["bilibili_account"]={"status":"needs_setup" if browser_missing else "ready",
        "optional":True,"missing_packages":browser_missing,
        "note":"The optional account adapter connects to a separately running local browser; authorization and a compatible browser are required."}
    return {"python": sys.version.split()[0], "ffmpeg": ffmpeg,
            "ffprobe": shutil.which("ffprobe"),
            "packages":packages,"capabilities":capabilities,
            "capability_note":"Readiness checks package discovery and local files, not actual inference or binary compatibility. Install only missing components for a needed capability; no setup action is performed.",
            "sam2_model":str(sam2_path) if sam2_path else None,
            "audio_source_models":separation,
            "semantic_models":semantic,
            "vision_distributions": distributions, "warnings": warnings,
            "cached_models": cached_models(), "configured_model": configured_model()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default=None)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    from video_browse import MODES
    browse=sub.add_parser("browse",help="Browse public Bilibili content or the dedicated account")
    browse.add_argument("mode",choices=MODES,nargs="?",default="home")
    browse.add_argument("--source")
    browse.add_argument("--query")
    browse.add_argument("--author-id",type=int)
    browse.add_argument("--page",type=int,default=1)
    browse.add_argument("--limit",type=int,default=12)
    browse.add_argument("--start",type=seconds)
    browse.add_argument("--end",type=seconds)
    browse.add_argument("--part",type=int)
    browse.add_argument("--account",action="store_true")
    account=sub.add_parser("bili-account",help="Dedicated Bilibili browser account")
    account.add_argument("operation",choices=("login","status","browser","open","like","favorite","follow","comment","danmaku","dynamic","upload"))
    account.add_argument("--source")
    account.add_argument("--text")
    account.add_argument("--time",type=seconds)
    account.add_argument("--author-id",type=int)
    account.add_argument("--file")
    account.add_argument("--title")
    account.add_argument("--description")
    account.add_argument("--tags",nargs="+")
    account.add_argument("--folder")
    account.add_argument("--account-id",type=int)
    cache_parser = sub.add_parser("cache", help="Inspect, prune or pin the managed media cache")
    cache_sub = cache_parser.add_subparsers(dest="cache_command", required=True)
    cache_sub.add_parser("status")
    prune_parser = cache_sub.add_parser("prune", help="Preview retention and capacity cleanup")
    prune_parser.add_argument("--apply", action="store_true", help="Apply instead of previewing")
    for verb in ("pin", "unpin"):
        cache_sub.add_parser(verb).add_argument("source")
    inspect = sub.add_parser("inspect")
    read = sub.add_parser("read")
    frames = sub.add_parser("frames")
    diar = sub.add_parser("diarize", help="Separate anonymous speakers from audio alone")
    evidence = sub.add_parser("evidence", help="Get synchronized audio, frames, speech and speaker evidence")
    sense = sub.add_parser("sense", help="Read a short synchronized perceptual window")
    scenes = sub.add_parser("scenes", help="Detect shot boundaries using PySceneDetect")
    ocr = sub.add_parser("ocr", help="Read visible text using RapidOCR")
    crop = sub.add_parser("crop", help="Read a selected region at source resolution before resizing")
    motion = sub.add_parser("motion", help="Measure visual change and dominant motion")
    track = sub.add_parser("track", help="Follow a selected region within a shot")
    observe = sub.add_parser("observe", help="Observe only the relevant modalities with adaptive precision")
    observe.add_argument("--start",type=seconds)
    observe.add_argument("--end",type=seconds)
    from adaptive_observation import FOCUSES
    observe.add_argument("--focus",choices=FOCUSES,default="auto")
    observe.add_argument("--roi",nargs=4,type=float,metavar=("X","Y","W","H"))
    observe.add_argument("--language")
    observe.add_argument("--query",help="Focused retrieval goal, using the selected observation modality.")
    observe.add_argument("--anchor",help="Existing source-local object or evidence ID to investigate.")
    observe.add_argument("--reference",nargs=2,type=seconds,metavar=("START","END"),
                         help="Search with an earlier observed audio or video example.")
    raw_audio = sub.add_parser("raw-audio",help="Read raw per-channel waveform and frequency evidence")
    raw_audio.add_argument("--start",type=seconds,required=True)
    raw_audio.add_argument("--end",type=seconds,required=True)
    timeline = sub.add_parser("timeline",help="Find existing evidence by time, literal text or local semantic similarity")
    timeline.add_argument("source")
    timeline.add_argument("--start",type=seconds,default=0)
    timeline.add_argument("--end",type=seconds)
    timeline.add_argument("--query")
    from timeline_index import KINDS
    timeline.add_argument("--kind",choices=KINDS)
    timeline.add_argument("--reference",nargs=2,type=seconds,metavar=("START","END"),
                          help="Find similar visual clips or, with --kind sound, audio clips from a same-source reference interval.")
    timeline.add_argument("--limit",type=int,default=60)
    timeline.add_argument("--offset",type=int,default=0)
    for parser in (inspect, read, frames, diar, evidence, sense, scenes, ocr, crop, motion, track,observe,raw_audio):
        parser.add_argument("source")
        parser.add_argument("--cookies", help="Explicit cookie file; never read browser cookies automatically.")
    inspect.add_argument("--refresh", action="store_true")
    read.add_argument("--language")
    read.add_argument("--model")
    read.add_argument("--backend", choices=["auto", "faster", "whisper"], default="auto")
    read.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    read.add_argument("--force-asr", action="store_true")
    read.add_argument("--refresh", action="store_true")
    read.add_argument("--words", action="store_true", help="Use ASR with word-level timing and confidence")
    read.add_argument("--diarize", action="store_true")
    read.add_argument("--speakers", type=int)
    read.add_argument("--pipeline", help="Existing local pyannote pipeline config")
    read.add_argument("--diarization-backend", choices=["auto","sherpa","pyannote","acoustic","embedding"], default="auto")
    diar.add_argument("--speakers", type=int)
    diar.add_argument("--pipeline")
    diar.add_argument("--backend", choices=["auto","sherpa","pyannote","acoustic","embedding"], default="auto")
    diar.add_argument("--segments", help="Optional existing transcript segments.json")
    diar.add_argument("--refresh", action="store_true")
    diar.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    evidence.add_argument("--start", type=seconds, default=0)
    evidence.add_argument("--end", type=seconds, default=15)
    evidence.add_argument("--step", type=float, default=3)
    evidence.add_argument("--segments")
    evidence.add_argument("--activity")
    evidence.add_argument("--no-frames", action="store_true")
    sense.add_argument("--start", type=seconds, default=0)
    sense.add_argument("--end", type=seconds, default=12)
    sense.add_argument("--step", type=float, default=2)
    sense.add_argument("--segments")
    sense.add_argument("--activity")
    sense.add_argument("--no-frames", action="store_true")
    sense.add_argument("--no-audio", action="store_true")
    sense.add_argument("--words", action="store_true", help="Transcribe only this short excerpt")
    sense.add_argument("--language")
    sense.add_argument("--no-events", action="store_true")
    sense.add_argument("--speakers", type=int, help="Known speaker count; use cached or run audio diarization")
    sense.add_argument("--diarize", action="store_true", help="Obtain speaker activity with automatic count")
    frame_scope=frames.add_mutually_exclusive_group(required=True)
    frame_scope.add_argument("--at", nargs="+", type=seconds, help="Seconds or HH:MM:SS")
    frame_scope.add_argument("--range", nargs=2, type=seconds, metavar=("START","END"),
                             help="Successive native frames, without sparse sampling.")
    frames.add_argument("--roi", nargs=4, type=float, metavar=("X","Y","W","H"),
                        help="Optional region for native-frame range.")
    frames.add_argument("--ffmpeg")
    frames.add_argument("--backend", choices=["auto","pyav","ffmpeg"], default="auto")
    frames.add_argument("--max-width", type=int, default=1280)
    scenes.add_argument("--start", type=seconds, default=0)
    scenes.add_argument("--end", type=seconds)
    ocr.add_argument("--at", nargs="+", type=seconds, required=True)
    ocr.add_argument("--roi", nargs=4, type=float, metavar=("X", "Y", "W", "H"))
    ocr.add_argument("--max-width", type=int, default=1280)
    crop.add_argument("--at", nargs="+", type=seconds, required=True)
    crop.add_argument("--roi", nargs=4, type=float, required=True, metavar=("X", "Y", "W", "H"))
    crop.add_argument("--max-edge", type=int, default=1920)
    for parser, step in ((motion, .25), (track, .1)):
        parser.add_argument("--start", type=seconds, required=True)
        parser.add_argument("--end", type=seconds, required=True)
        parser.add_argument("--step", type=float, default=step)
        parser.add_argument("--max-edge", type=int, default=480)
    track.add_argument("--roi", nargs=4, type=float, required=True, metavar=("X", "Y", "W", "H"))
    motion.add_argument("--roi", nargs=4, type=float, metavar=("X","Y","W","H"))
    track.add_argument("--tracker", choices=["auto", "sam2", "mil", "kcf", "csrt"], default="auto")
    track.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    track.add_argument("--correct", nargs=5, type=float, action="append", metavar=("T","X","Y","W","H"),
                       help="SAM2: reinitialize at a later source time with a normalized box.")
    show = sub.add_parser("transcript")
    show.add_argument("segments")
    show.add_argument("--start", type=seconds, default=0)
    show.add_argument("--end", type=seconds)
    a = p.parse_args()
    try:
        if a.command == "doctor":
            result = doctor()
            print(json.dumps(result, ensure_ascii=True, indent=2))
        elif a.command=="browse":
            from video_browse import browse
            result=browse(a.mode,a.source,a.query,a.author_id,a.page,a.limit,
                          a.start,a.end,a.part,account=a.account)
            print(json.dumps(result,ensure_ascii=True,indent=2))
        elif a.command=="bili-account":
            from bilibili_account import cli
            result=cli(a)
            print(json.dumps(result,ensure_ascii=True,indent=2))
        else:
            root = cache_root(a.cache_dir)
            paths = tuple(getattr(a, name, None) for name in ("segments", "activity", "source"))
            from model_runtime import POOL
            with POOL.operation(),cache.operation(root, paths, maintain=a.command != "cache") as session:
                result = run_command(a, root, session.policy)
                if a.command != "cache":
                    cache.touch_result(result)
                # Keep files protected through result serialization.
                print(json.dumps(result, ensure_ascii=True, indent=2))
    except Exception as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


def set_source_pin(source, root, keep):
    if keep:
        _, _, directory = source_cache(source, root)
    else:
        _, _, identity = source_info(source)
        directory = root / hashlib.sha256(identity.encode()).hexdigest()[:24]
        if not directory.exists():
            return {"key": directory.name, "pinned": False}
    return cache.set_pin(directory, keep)


def run_command(a, root, policy):
    if a.command in ("observe","raw-audio"):
        import adaptive_observation as adaptive
        if a.command=="observe":
            return adaptive.observe(a.source,a.start,a.end,a.focus,a.roi,a.language,root,a.cookies,
                                    query=a.query,anchor=a.anchor,reference=a.reference)
        return adaptive.raw_audio(a.source,a.start,a.end,root,a.cookies)
    if a.command == "timeline":
        import timeline_index
        return timeline_index.lookup(a.source,a.start,a.end,a.query,a.kind,a.limit,a.offset,root,a.reference)
    if a.command == "cache":
        if a.cache_command == "status":
            return cache.status(root, policy)
        if a.cache_command == "prune":
            return cache.prune(root, policy, apply=a.apply)
        return set_source_pin(a.source, root, a.cache_command == "pin")
    if a.command == "inspect":
        source, local, directory = source_cache(a.source, root)
        return metadata(source, local, directory, a.cookies, a.refresh)
    if a.command == "read":
        result = read_video(a.source, root, a.language, a.model, a.backend,
                            a.device, a.force_asr, a.cookies, a.refresh, a.words)
        if a.diarize or a.speakers is not None or a.pipeline:
            import media_evidence as me
            result = me.augment(result, a.source, root, a.speakers, a.pipeline, a.refresh, a.device, a.cookies, a.diarization_backend)
        return result
    if a.command == "diarize":
        import media_evidence as me
        return me.diarize(a.source, root, a.speakers, a.pipeline, a.segments, a.refresh, a.device, a.cookies, a.backend)
    if a.command == "evidence":
        import media_evidence as me
        return me.evidence(a.source, a.start, a.end, a.step, root, a.segments, a.activity, not a.no_frames, a.cookies)
    if a.command == "sense":
        import sensory_window as sw
        if not a.no_audio and not a.activity and (a.diarize or a.speakers is not None):
            from adaptive_observation import scoped_speakers
            a.activity=scoped_speakers(a.source,a.start,a.end,root,a.speakers,a.cookies)["rows"]
        return sw.sense(a.source, a.start, a.end, a.step, root, a.segments, a.activity,
                        not a.no_frames, not a.no_audio, a.words, a.language, not a.no_events, a.cookies)
    if a.command == "frames":
        if a.range is not None:
            if a.ffmpeg or a.backend=="ffmpeg":
                raise VideoError("Native-frame ranges require PyAV.")
            from temporal_evidence import native_frame_page
            return native_frame_page(a.source,*a.range,root,a.cookies,a.max_width,a.roi)
        if a.roi is not None:
            raise VideoError("Use crop for explicit timestamps with a region.")
        return extract_frames(a.source, a.at, root, a.ffmpeg, a.cookies, a.max_width, a.backend)
    if a.command in ("scenes", "ocr"):
        import visual_evidence as ve
        if a.command == "scenes":
            return ve.detect_scenes(a.source, a.start, a.end, root, a.cookies)
        return ve.read_ocr(a.source, a.at, root, a.roi, a.max_width, a.cookies)
    if a.command in ("crop", "motion", "track"):
        import motion_evidence as visual
        if a.command == "crop":
            return visual.crop_frames(a.source, a.at, a.roi, root, a.max_edge, a.cookies)
        if a.command == "motion":
            return visual.scan_motion(a.source, a.start, a.end, a.step, root, a.max_edge, a.cookies,roi=a.roi)
        corrections=[{"time":v[0],"roi":v[1:]} for v in (a.correct or [])]
        return visual.track_region(a.source, a.start, a.end, a.roi, a.step, root, a.max_edge, a.tracker, a.cookies,
                                   a.device, corrections)
    return segment_range(a.segments, a.start, a.end)


if __name__ == "__main__":
    raise SystemExit(main())
