"""Reusable PyAV frame decoding with presentation timestamps."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import importlib.util
import subprocess

SCHEMA = 1
# Dense requests share sequential decoding; sparse requests seek on the same
# open container. This is a scheduling heuristic, not an accuracy threshold.
SEEK_GAP_SECONDS = 3


def has_pyav():
    return importlib.util.find_spec("av") is not None and importlib.util.find_spec("PIL") is not None


def sidecar(path):
    return path.with_suffix(".json")


def cached(path, ms, require_pts=False, backend=None):
    if not path.is_file() or not path.stat().st_size:
        return None
    p = sidecar(path)
    if not p.exists():
        if require_pts or backend:
            return None
        return {"actual_time": None, "pts": None, "time_base": None,
                "decoder": "legacy-cache", "timestamp_status": "unavailable"}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if (data["schema"] != SCHEMA or data["request_ms"] != ms or
            data["image_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            return None
        if backend and data["decoder"] != backend:
            return None
        if require_pts and (data.get("actual_time") is None or data.get("pts") is None):
            return None
        if require_pts and data.get("origin_kind")=="stream.start_time":
            return None
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_record(path, ms, info):
    data = {"schema": SCHEMA, "request_ms": ms, **info,
            "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    p = sidecar(path)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=True), encoding="utf-8")
    tmp.replace(p)
    return data


def presentation_origin(container, stream):
    if container.start_time is not None:
        return Fraction(container.start_time, 1_000_000), "container.start_time"
    # Without a format start timestamp, choose one common origin for every
    # timestamped AV stream in this container, not a different zero per track.
    starts=[Fraction(s.start_time)*s.time_base for s in container.streams
            if s.type in ("audio","video") and s.start_time is not None and s.time_base
            and not (s.type=="video" and bool(getattr(s.disposition,"attached_pic",0)&s.disposition))]
    if starts:
        return min(starts),"earliest_av_stream.start_time"
    if stream.start_time is not None and stream.time_base is not None:
        return Fraction(stream.start_time) * stream.time_base, "stream.start_time"
    return Fraction(0), "assumed-zero"


def frame_image(frame, max_width=None, max_height=None):
    # PyAV exposes display-matrix rotation on decoded frames. Apply it before
    # scaling, to match the displayed image rather than the coded orientation.
    from PIL import Image
    image = frame.to_image()
    rotation = float(getattr(frame, "rotation", 0) or 0)
    if rotation:
        image = image.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
    scale = min(1.0, max_width / image.width if max_width else 1.0,
                max_height / image.height if max_height else 1.0)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.LANCZOS)
    return image, rotation


def target_groups(targets):
    """Yield adjacent time groups; targets are sorted unique millisecond keys."""
    group = []
    for ms in sorted(set(targets)):
        if group and ms-group[-1] > SEEK_GAP_SECONDS * 1000:
            yield group
            group = []
        group.append(ms)
    if group:
        yield group


def iter_pyav(media, targets, allow_partial=False):
    """Yield (requested_ms, decoded frame, timestamp provenance) on one container.

    Reused by still extraction, crops, motion and tracking. Frames remain in
    memory only as long as the consumer needs them. A partial sequence is
    permitted only when explicitly requested by an interval-based consumer.
    """
    import av
    with av.open(str(media)) as container:
        if not container.streams.video:
            raise ValueError("Media has no video stream.")
        stream = next((s for s in container.streams.video
                       if not bool(getattr(s.disposition, "attached_pic", 0) & s.disposition)),
                      container.streams.video[0])
        origin, origin_kind = presentation_origin(container, stream)
        if stream.time_base is None:
            raise ValueError("Video stream has no time base.")
        # Avoid re-opening codecs for every requested frame.
        for group in target_groups(targets):
            first = Fraction(group[0], 1000)
            offset = math.floor((first+origin)/stream.time_base)
            if first > 0 or origin != 0:
                container.seek(offset, stream=stream, backward=True, any_frame=False)
            index = 0
            last_time = None
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    continue
                absolute = Fraction(frame.pts) * frame.time_base
                relative = absolute - origin
                # Presentation timestamps must be monotone for this selection.
                if last_time is not None and relative < last_time:
                    raise ValueError("Non-monotone video PTS; cannot select a reliable frame.")
                last_time = relative
                if relative < Fraction(group[index], 1000):
                    continue
                while index < len(group) and relative >= Fraction(group[index], 1000):
                    ms = group[index]
                    info = {"actual_time": float(relative), "pts": int(frame.pts),
                            "time_base": str(frame.time_base), "pts_time": float(absolute),
                            "timeline_origin": float(origin), "origin_kind": origin_kind,
                            "timestamp_status": "decoded-pts",
                            "decoder": "pyav", "selection": "at-or-after",
                            "stream_index": stream.index,
                            "rotation_degrees": float(getattr(frame, "rotation", 0) or 0)}
                    yield ms, frame, info
                    index += 1
                if index == len(group):
                    break
            if index < len(group) and not allow_partial:
                raise ValueError(f"No decoded frame at/after {group[index]/1000:g}s.")


def decode_pyav(media, targets, max_width):
    """Write requested first frames at/after their canonical times."""
    previous = None
    image = None
    for ms, frame, info in iter_pyav(media, targets):
        key = (info["stream_index"], info["pts"], info["time_base"])
        if key != previous:
            image, rotation = frame_image(frame, max_width)
            previous = key
        path = targets[ms]
        tmp = path.with_name(path.stem + ".tmp.jpg")
        image.save(tmp, format="JPEG", quality=90)
        tmp.replace(path)
        yield ms, save_record(path, ms, {**info, "width": image.width, "height": image.height})


def iter_native(media,start,end=None,stats=None):
    """Decode every presentation frame in [start,end), with exact time provenance."""
    import av
    first=Fraction(str(start)) if not isinstance(start,Fraction) else start
    stop=None if end is None else Fraction(str(end)) if not isinstance(end,Fraction) else end
    stats=stats if stats is not None else {}
    stats.update(decoded_frames=0,missing_pts=0,first_frame=None,last_frame=None,
                 reached_boundary=False,eof=False,max_frame_gap=0.0)
    with av.open(str(media)) as container:
        stream=next((s for s in container.streams.video
                     if not bool(getattr(s.disposition,"attached_pic",0)&s.disposition)),None)
        if stream is None or stream.time_base is None:
            raise ValueError("No timestamped video stream.")
        origin,origin_kind=presentation_origin(container,stream)
        if first>0 or origin!=0:
            container.seek(math.floor((first+origin)/stream.time_base),
                           stream=stream,backward=True,any_frame=False)
        previous=None
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                stats["missing_pts"]+=1
                continue
            relative=Fraction(frame.pts)*frame.time_base-origin
            if relative<first:
                continue
            if stop is not None and relative>=stop:
                stats["reached_boundary"]=True
                return
            if previous is not None and relative<previous:
                raise ValueError("Non-monotone presentation timestamps.")
            t=float(relative)
            if previous is not None:
                stats["max_frame_gap"]=max(stats["max_frame_gap"],float(relative-previous))
            previous=relative
            stats["decoded_frames"]+=1
            if stats["first_frame"] is None:
                stats["first_frame"]=t
            stats["last_frame"]=t
            duration=getattr(frame,"duration",None)
            stats["last_frame_end"]=float(relative+duration*frame.time_base) if duration else None
            yield frame,{"actual_time":t,"presentation_time":str(relative),
                         "pts":int(frame.pts),"time_base":str(frame.time_base),
                         "timeline_origin":float(origin),"origin_kind":origin_kind,
                         "stream_index":stream.index,"decoder":"pyav",
                         "timestamp_status":"decoded-pts","selection":"native-frame",
                         "rotation_degrees":float(getattr(frame,"rotation",0) or 0)}
        stats["eof"]=True
        if stop is not None and stats.get("last_frame_end") is not None:
            stats["reached_boundary"]=stats["last_frame_end"]>=float(stop)-1e-6


def iter_exact(media,times):
    """Reopen chosen native frames exactly, avoiding millisecond rounding."""
    from contextlib import closing
    targets=sorted({Fraction(t) for t in times})
    groups=[]
    for t in targets:
        if not groups or t-groups[-1][-1]>SEEK_GAP_SECONDS:
            groups.append([])
        groups[-1].append(t)
    for group in groups:
        i=0
        with closing(iter_native(media,group[0])) as seq:
            for frame,info in seq:
                t=Fraction(info["presentation_time"])
                if t<group[i]:
                    continue
                if t!=group[i]:
                    raise ValueError("The selected native frame could not be recovered.")
                yield frame,info
                i+=1
                if i==len(group):
                    break
        if i!=len(group):
            raise ValueError("Incomplete native-frame recovery.")


def decode_ffmpeg(media, targets, max_width, executable):
    """Legacy compatibility backend; never pretend request time is actual PTS."""
    for ms, path in sorted(targets.items()):
        tmp = path.with_name(path.stem + ".tmp.jpg")
        subprocess.run([str(executable), "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", str(ms/1000), "-i", str(media), "-frames:v", "1",
                        "-vf", f"scale='min({max_width},iw)':-2", "-q:v", "3", str(tmp)],
                       check=True, timeout=120)
        if not tmp.is_file() or not tmp.stat().st_size:
            raise ValueError(f"No frame at {ms/1000:g}s.")
        tmp.replace(path)
        yield ms, save_record(path, ms, {"actual_time": None, "pts": None, "time_base": None,
                                        "decoder": "ffmpeg", "timestamp_status": "unavailable",
                                        "selection": "ffmpeg-seek"})
