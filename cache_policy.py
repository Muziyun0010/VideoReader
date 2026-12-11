"""Bounded, local cache retention. Standard library only; never touches model files."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
from urllib.parse import urlsplit

ENTRY = ".video-reader-entry.json"
PIN = ".video-reader-pin"
OWNER = "VideoReader/cache-v1"
KEY = re.compile(r"[0-9a-f]{24}")
VARIANT = re.compile(r"[0-9a-f]{16}")
MEDIA = re.compile(
    r"(?:audio|video)(?:\.f[0-9A-Za-z_-]+)?\."
    r"(?:3g2|3gp|aac|ac3|aiff|alac|amr|ape|asf|avi|caf|f4a|f4v|flac|flv|m2ts|m4a|m4b|m4v|mka|mkv|mov|mp2|mp3|mp4|mpeg|mpg|mts|oga|ogg|ogv|opus|rm|rmvb|ts|vob|wav|webm|wma|wmv|wv)"
    r"(?:(?:\.part(?:-Frag\d+)?)|\.ytdl|\.temp)*", re.I)
FRAME = re.compile(r"(\d{12}-\d{3,4})(?:(?:\.tmp)?\.jpg|\.json(?:\.tmp)?)")
CLIP = re.compile(r"\d+-\d+(?:\.tmp)?\.wav")
TRANSCRIPT = re.compile(r"transcript-[0-9a-f]{16}")
DIARIZATION = re.compile(r"diarization-[0-9a-f]{16}")
STATE = threading.local()


def _number(name, default):
    value = float(os.environ.get(name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


@dataclass(frozen=True)
class Policy:
    max_bytes: int = 5 * 1024**3
    material_seconds: float = 7 * 86400
    result_seconds: float = 30 * 86400
    grace_seconds: float = 30 * 60
    auto: bool = True

    @classmethod
    def from_env(cls):
        return cls(int(_number("VIDEO_READER_CACHE_MAX_GIB", 5) * 1024**3),
                   _number("VIDEO_READER_CACHE_MATERIAL_DAYS", 7) * 86400,
                   _number("VIDEO_READER_CACHE_RESULT_DAYS", 30) * 86400,
                   _number("VIDEO_READER_CACHE_GRACE_MINUTES", 30) * 60,
                   os.environ.get("VIDEO_READER_CACHE_AUTO", "1").lower()
                   not in ("0", "false", "no", "off"))

    def as_dict(self):
        return dict(max_bytes=self.max_bytes, material_ttl_seconds=self.material_seconds,
                    result_ttl_seconds=self.result_seconds, grace_seconds=self.grace_seconds,
                    auto=self.auto)


def _safe_stat(path):
    """Never follow links or Windows junctions/reparse points inside the cache."""
    try:
        s = path.lstat()
    except (OSError, ValueError):
        return None
    if stat.S_ISLNK(s.st_mode) or getattr(s, "st_file_attributes", 0) & 0x400:
        return None
    if stat.S_ISREG(s.st_mode) and s.st_nlink > 1:
        return None
    return s


def _safe_file(path):
    s = _safe_stat(path)
    return s is not None and stat.S_ISREG(s.st_mode)


def _safe_dir(path):
    s = _safe_stat(path)
    return s is not None and stat.S_ISDIR(s.st_mode)


def _safe_chain(root, path):
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return False
    p = root
    if not _safe_dir(p):
        return False
    for part in parts[:-1]:
        p = p / part
        if not _safe_dir(p):
            return False
    return bool(parts) and _safe_file(path)


def _small_json(path):
    if not _safe_file(path) or path.stat().st_size > 65536:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _hash(identity):
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def owner(directory):
    if not KEY.fullmatch(directory.name) or not _safe_dir(directory):
        return None
    marker = directory / ENTRY
    data = _small_json(marker)
    if data is not None:
        return data if data.get("owner") == OWNER and data.get("key") == directory.name else None
    # Legacy caches had metadata, but no marker. Validate the old identity
    # instead of treating arbitrary directories with hash-like names as ours.
    if marker.exists() or marker.is_symlink():
        return None
    data = _small_json(directory / "metadata.json")
    if not data or not isinstance(data.get("source"), str):
        return None
    source = data["source"]
    local = data.get("local")
    if local is False:
        try:
            u = urlsplit(source)
            valid = u.scheme in ("http", "https") and bool(u.hostname) and _hash(source) == directory.name
        except ValueError:
            valid = False
    elif local is True:
        try:
            p = Path(source)
            s = p.stat()
            valid = p.is_file() and _hash(f"{p.resolve()}:{s.st_size}:{s.st_mtime_ns}") == directory.name
        except (OSError, ValueError):
            valid = False
    else:
        valid = False
    if valid:
        return {"owner": OWNER, "key": directory.name, "source": source, "local": local}
    return None


def _mark(directory, data):
    p = directory / ENTRY
    if not p.exists():
        # Exclusive creation: never overwrite a file the caller placed there.
        with p.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)


def create_entry(root, source, local, identity):
    root.mkdir(parents=True, exist_ok=True)
    key = _hash(identity)
    directory = root / key
    if directory.exists() or directory.is_symlink():
        if not _safe_dir(directory):
            raise ValueError("Unsafe cache entry path.")
        current = owner(directory)
        if current is None:
            # An old interrupted operation might have created an empty entry.
            # Never adopt a nonempty unverified directory.
            if any(directory.iterdir()):
                raise ValueError("Unrecognized existing cache directory; refusing to overwrite it.")
        elif current.get("source") != source or current.get("local") != local:
            raise ValueError("Cache identity mismatch.")
    else:
        directory.mkdir()
    _mark(directory, {"owner": OWNER, "key": key, "source": source, "local": local})
    return directory


def _base_name(name):
    return name[:-4] if name.endswith(".tmp") else name


def classify(parts):
    """Return (tier, eviction-unit key) only for known generated files."""
    if not parts:
        return None
    head, tail = parts[0], parts[1:]
    if len(parts) == 1:
        if MEDIA.fullmatch(head):
            return "material", parts
        if _base_name(head) == "metadata.json":
            return "result", ("metadata.json",)
        if head in ("timeline-v1.sqlite3","timeline-v1.sqlite3-journal",
                    "timeline-v1.sqlite3-wal","timeline-v1.sqlite3-shm"):
            return "result", ("timeline-v1.sqlite3",)
    if len(tail) == 1:
        if head == "frames" and FRAME.fullmatch(tail[0]):
            # Frame and timestamp sidecar expire together.
            return "material", ("frames", FRAME.fullmatch(tail[0]).group(1))
        if head == "evidence" and CLIP.fullmatch(tail[0]):
            return "material", parts
        if head == "observations" and re.fullmatch(r"(?:scenes|ocr)-[0-9a-f]{16}\.json", _base_name(tail[0])):
            return "result", (head,_base_name(tail[0]))
        if TRANSCRIPT.fullmatch(head) and (
            _base_name(tail[0]) in ("manifest.json", "segments.json", "transcript.txt")
            or re.fullmatch(r"captions\.(?:vtt|srt|json3|json)(?:\.tmp)?", tail[0])):
            return "result", (head,)
    if head == "sense" and len(tail) == 2 and VARIANT.fullmatch(tail[0]):
        name = _base_name(tail[1])
        if re.fullmatch(r"words-[0-9a-f]{16}\.json", name):
            return "result", (head, tail[0], name)
        if name in ("source-audio.wav", "source-audio.tmp.wav", "audio-timing.json", "frames.jpg", "acoustic.png",
                    "acoustic_trace.json", "sense.json"):
            return "material", (head, tail[0])
    if head == "visual" and len(tail) == 2 and VARIANT.fullmatch(tail[0]):
        name = _base_name(tail[1])
        if name in ("manifest.json","scan-trace.json"):
            return "result", (head, tail[0], name)
        if re.fullmatch(r"(?:preview|crop-\d{12}|sample-\d{4}|object-\d{6,})(?:\.tmp)?\.jpg", tail[1]):
            return "material", (head, tail[0], tail[1].replace(".tmp.jpg", ".jpg"))
        if re.fullmatch(r"object-ref-\d{6,}(?:\.tmp)?\.png",tail[1]):
            return "material",(head,tail[0],tail[1].replace(".tmp.png",".png"))
        if name in ("object-tail.npz","object-tail.tmp.npz"):
            return "material", (head,tail[0],"object-tail.npz")
        if name in ("temporal-fields.npz","temporal-fields.tmp.npz","temporal-preview.jpg","temporal-preview.tmp.jpg",
                    "temporal-phases.jpg","temporal-phases.tmp.jpg",
                    "temporal-structure.jpg","temporal-structure.tmp.jpg"):
            return "material",(head,tail[0],name.replace(".tmp.","."))
    if head == "audio-window" and len(tail)==2 and VARIANT.fullmatch(tail[0]):
        name=_base_name(tail[1])
        if name in ("manifest.json","audio-timing.json","sound-events.json"):
            return "result",(head,tail[0],name)
        if re.fullmatch(r"voice-detail-[0-9a-f]{16}\.json",name):
            return "result",(head,tail[0],name)
        if name in ("source-audio.wav","source-audio.tmp.wav","raw-audio.png","raw-audio.tmp.png"):
            return "material",(head,tail[0],name.replace(".tmp.","."))
    if head == "audio-sources" and len(tail)==2 and VARIANT.fullmatch(tail[0]):
        name=_base_name(tail[1])
        if name=="manifest.json":
            return "result",(head,tail[0],name)
        if re.fullmatch(r"voice-detail-[0-9a-f]{16}\.json",name):
            return "result",(head,tail[0],name)
        if re.fullmatch(r"stem-[1-3](?:\.tmp)?\.wav",tail[1]) or re.fullmatch(r"(?:sources|vocals|background)(?:\.tmp)?\.png",tail[1]):
            return "material",(head,tail[0],tail[1].replace(".tmp.","."))
    if DIARIZATION.fullmatch(head) and tail:
        parents, name = parts[:-1], _base_name(parts[-1])
        base = (head, "embedding-recovery-v1") if len(parts)>2 and parts[1]=="embedding-recovery-v1" else (head,)
        if parents == base and name in ("speaker_activity.json", "diarization.json"):
            return "result", base + ("@activity",)
        if len(parents)==len(base)+1 and parents[:-1]==base and VARIANT.fullmatch(parents[-1]) and name in ("segments.json","transcript.txt","manifest.json"):
            return "result", parents
    return None


def known_dir(parts):
    if not parts:
        return True
    h, tail = parts[0], parts[1:]
    if h in ("frames", "evidence", "observations"):
        return not tail
    if h in ("sense", "visual", "audio-window","audio-sources"):
        return not tail or len(tail)==1 and bool(VARIANT.fullmatch(tail[0]))
    if TRANSCRIPT.fullmatch(h):
        return not tail
    if DIARIZATION.fullmatch(h):
        return (not tail or len(tail)==1 and (tail[0]=="embedding-recovery-v1" or VARIANT.fullmatch(tail[0]))
                or len(tail)==2 and tail[0]=="embedding-recovery-v1" and bool(VARIANT.fullmatch(tail[1])))
    return False


@dataclass
class Unit:
    directory: Path
    tier: str
    key: tuple
    files: list = field(default_factory=list)
    bytes: int = 0
    last_used: float = 0

    @property
    def id(self):
        return (self.directory.name, self.key)


@dataclass
class Inventory:
    units: list = field(default_factory=list)
    entries: dict = field(default_factory=dict)
    unknown_paths: int = 0
    dirs: list = field(default_factory=list)


def inventory(root):
    found = Inventory()
    for directory in root.iterdir():
        if not KEY.fullmatch(directory.name):
            continue
        data = owner(directory)
        if data is None:
            found.unknown_paths += 1
            continue
        pinned = _safe_file(directory / PIN)
        found.entries[directory.name] = dict(source=data.get("source"), pinned=pinned,
                                             directory=directory, owner=data)
        groups = {}
        for current, dirs, files in os.walk(directory, followlinks=False):
            parent = Path(current)
            keep = []
            for name in dirs:
                p = parent / name
                if known_dir(p.relative_to(directory).parts) and _safe_dir(p):
                    keep.append(name)
                    found.dirs.append(p)
                else:
                    found.unknown_paths += 1
            dirs[:] = keep
            for name in files:
                p = parent / name
                if parent == directory and name in (ENTRY, PIN):
                    continue
                key = classify(p.relative_to(directory).parts)
                s = _safe_stat(p)
                if key is None or s is None or not stat.S_ISREG(s.st_mode):
                    found.unknown_paths += 1
                    continue
                tier, unit_key = key
                unit = groups.setdefault(unit_key, Unit(directory, tier, unit_key))
                unit.files.append((p, s))
                unit.bytes += s.st_size
                unit.last_used = max(unit.last_used, s.st_mtime)
        found.units.extend(groups.values())
    return found


def _active():
    return getattr(STATE, "session", None)


def touch(path):
    """Refresh a managed file's access timestamp, and protect its unit for this call."""
    session = _active()
    if session is None or path is None:
        return
    try:
        p = Path(os.path.abspath(path))
        rel = p.relative_to(session.root)
        if len(rel.parts) < 2:
            return
        directory = session.root / rel.parts[0]
        if owner(directory) is None or not _safe_chain(session.root, p):
            return
        unit = classify(rel.parts[1:])
        if unit is None:
            return
        session.protected.add((directory.name, unit[1]))
        if os.utime in os.supports_follow_symlinks:
            os.utime(p, None, follow_symlinks=False)
        elif _safe_chain(session.root, p):
            # Windows Python does not always support the no-follow argument.
            os.utime(p, None)
    except (OSError, ValueError, TypeError):
        return


def touch_result(value):
    # Only absolute paths inside the managed cache can be refreshed. Text,
    # external original files, and model/config paths are ignored.
    if isinstance(value, dict):
        for v in value.values():
            touch_result(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            touch_result(v)
    elif isinstance(value, str) and len(value) < 4096:
        try:
            if Path(value).is_absolute():
                touch(value)
        except (OSError, ValueError):
            pass


@contextmanager
def root_lock(root, timeout=600):
    """Cross-platform process lock. Separate cache roots can run concurrently."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".video-reader.lock"
    if lock.is_symlink() or (lock.exists() and not _safe_file(lock)):
        raise ValueError("Unsafe cache lock path.")
    f = lock.open("a+b")
    acquired = False
    try:
        # Windows locks bytes, so keep one byte present. A process crash releases
        # the OS lock; stale lock files do not block the next invocation.
        if f.seek(0, 2)==0:
            f.write(b"\0")
            f.flush()
        deadline = time.monotonic()+timeout
        while not acquired:
            f.seek(0)
            try:
                if os.name=="nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (OSError, BlockingIOError):
                if time.monotonic()>=deadline:
                    raise TimeoutError("Another operation is using this VideoReader cache.")
                time.sleep(.15)
        yield
    finally:
        if acquired:
            f.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


@dataclass
class Session:
    root: Path
    policy: Policy
    protected: set = field(default_factory=set)


@contextmanager
def operation(root, paths=(), maintain=True, policy=None):
    """Protect the complete public CLI/MCP operation, including its returned files."""
    root = Path(root).expanduser().resolve()
    previous = _active()
    if previous is not None and previous.root == root:
        for path in paths:
            touch(path)
        yield previous
        return
    with root_lock(root):
        session = Session(root, policy or Policy.from_env())
        STATE.session = session
        try:
            for path in paths:
                touch(path)
            yield session
        finally:
            try:
                if maintain and session.policy.auto:
                    report = prune(root, session.policy, apply=True, protected=session.protected)
                    if report["removed_units"] or report["over_budget_bytes"] or report["errors"]:
                        print("VideoReader cache: "+json.dumps({
                            "removed_units":report["removed_units"],"reclaimed_bytes":report["reclaimed_bytes"],
                            "over_budget_bytes":report["over_budget_bytes"],"errors":report["errors"]
                        }, ensure_ascii=True), file=sys.stderr)
            except Exception as exc:
                # Cleanup failure must not hide an otherwise valid media result.
                print(f"VideoReader cache maintenance warning: {exc}", file=sys.stderr)
            finally:
                STATE.session = previous


def _snapshot(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _delete_unit(root, unit):
    removed = 0
    errors = []
    for path, old in unit.files:
        try:
            s = _safe_stat(path)
            if not _safe_chain(root,path) or s is None or _snapshot(s)!=_snapshot(old):
                raise OSError("File changed or is no longer a regular cache file.")
            path.unlink()
            removed += old.st_size
        except OSError as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
    return removed, errors


def _remove_empty(inv, protected, now, grace):
    # Only rmdir known generated directories; never recursively delete unknown
    # contents. A recently created empty directory is retained for a retry.
    for d in sorted(inv.dirs,key=lambda p:len(p.parts),reverse=True):
        if any(entry["pinned"] and d.is_relative_to(entry["directory"]) for entry in inv.entries.values()):
            continue
        s = _safe_stat(d)
        if s and now-s.st_mtime>=grace and _safe_dir(d):
            try:
                d.rmdir()
            except OSError:
                pass
    protected_entries = {key for key,_ in protected}
    for key, entry in inv.entries.items():
        d=entry["directory"]
        if entry["pinned"] or key in protected_entries or not _safe_dir(d):
            continue
        try:
            if list(d.iterdir()) == [d/ENTRY] and _safe_file(d/ENTRY):
                if now-(d/ENTRY).stat().st_mtime>=grace:
                    (d/ENTRY).unlink()
                    d.rmdir()
            elif not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def status(root, policy=None):
    policy = policy or Policy.from_env()
    inv=inventory(root)
    entries=[]
    for key,data in inv.entries.items():
        units=[u for u in inv.units if u.directory.name==key]
        entries.append({"key":key,"source":data["source"],"pinned":data["pinned"],
                        "bytes":sum(u.bytes for u in units),"units":len(units),
                        "last_used_epoch":max((u.last_used for u in units),default=None)})
    entries.sort(key=lambda e:e["bytes"],reverse=True)
    total=sum(u.bytes for u in inv.units)
    return {"cache_root":str(root),"policy":policy.as_dict(),"managed_bytes":total,
            "material_bytes":sum(u.bytes for u in inv.units if u.tier=="material"),
            "result_bytes":sum(u.bytes for u in inv.units if u.tier=="result"),
            "pinned_bytes":sum(e["bytes"] for e in entries if e["pinned"]),
            "over_budget_bytes":max(0,total-policy.max_bytes) if policy.max_bytes else 0,
            "entry_count":len(entries),"unit_count":len(inv.units),
            "unmanaged_paths_skipped":inv.unknown_paths,
            "entries":entries[:100],"entries_truncated":len(entries)>100}


def prune(root, policy=None, apply=False, protected=(), now=None):
    policy=policy or Policy.from_env()
    now=time.time() if now is None else now
    protected=set(protected)
    inv=inventory(root)
    before=sum(u.bytes for u in inv.units)
    remaining=before
    reclaimed=0
    selected=[]
    errors=[]
    removed_ids=set()
    pinned_bytes=sum(u.bytes for u in inv.units if inv.entries[u.directory.name]["pinned"])
    blocked_bytes=0

    def eligible(u):
        return (not inv.entries[u.directory.name]["pinned"] and u.id not in protected
                and now-u.last_used>=policy.grace_seconds)

    def remove(u,reason):
        nonlocal remaining,reclaimed
        if apply:
            # Stamp a validated legacy entry before evicting its metadata.
            try:
                _mark(u.directory,inv.entries[u.directory.name]["owner"])
            except OSError as exc:
                errors.append(str(exc))
                removed_ids.add(u.id)
                return
            amount,issues=_delete_unit(root,u)
            errors.extend(issues)
        else:
            amount=u.bytes
        remaining-=amount
        reclaimed+=amount
        removed_ids.add(u.id)
        selected.append({"entry":u.directory.name,"unit":"/".join(u.key),
                         "tier":u.tier,"reason":reason,"bytes":amount})

    # Age limits first; then evict the oldest cheap-to-recreate materials
    # before text/diarization results, until the configured budget is met.
    ordered=sorted(inv.units,key=lambda u:(u.tier!="material",u.last_used))
    for u in ordered:
        if not eligible(u):
            blocked_bytes+=u.bytes
            continue
        ttl=policy.material_seconds if u.tier=="material" else policy.result_seconds
        if ttl and now-u.last_used>=ttl:
            remove(u,"idle-expired")
    if policy.max_bytes and remaining>policy.max_bytes:
        for u in ordered:
            if remaining<=policy.max_bytes:
                break
            if u.id not in removed_ids and eligible(u):
                remove(u,"capacity")
    if apply:
        _remove_empty(inv,protected,now,policy.grace_seconds)
    return {"applied":apply,"policy":policy.as_dict(),"before_bytes":before,
            "after_bytes":remaining,"reclaimed_bytes":reclaimed,
            "removed_units":len(selected),"pinned_bytes":pinned_bytes,
            "protected_or_grace_bytes":max(0,blocked_bytes-pinned_bytes),
            "over_budget_bytes":max(0,remaining-policy.max_bytes) if policy.max_bytes else 0,
            "unmanaged_paths_skipped":inv.unknown_paths,
            "units":selected[:100],"units_truncated":len(selected)>100,"errors":errors[:20]}


def set_pin(directory, keep):
    if owner(directory) is None:
        raise ValueError("Not a recognized VideoReader cache entry.")
    path=directory/PIN
    if keep:
        if path.is_symlink() or path.exists() and not _safe_file(path):
            raise ValueError("Unsafe pin marker.")
        if not path.exists():
            with path.open("x",encoding="utf-8") as f:
                f.write(OWNER+"\n")
    elif _safe_file(path):
        # Only remove a marker written by this program.
        if path.read_text(encoding="utf-8")==OWNER+"\n":
            path.unlink()
        else:
            raise ValueError("Unrecognized pin marker; not removed.")
    return {"key":directory.name,"pinned":_safe_file(path)}
