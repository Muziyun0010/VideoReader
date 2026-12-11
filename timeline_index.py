"""Incremental, source-local index of retained observation evidence.

Literal lookup needs no inference; natural-language queries can additionally
rank cached evidence with local encoders. No network access or downloads.
SQLite is disposable: original evidence files remain authoritative.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

import cache_policy as cache
import video_reader as vr

DB_NAME = "timeline-v1.sqlite3"
KINDS = ("speech","speaker","speech_activity","frame","ocr","scene","motion",
         "track","sound","acoustic","crop","clip","object")


def _json(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def _numeric(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):
        return None


def _time(row, key):
    return _numeric(row.get(key))


def _payload(row, keys):
    return {k:row[k] for k in keys if k in row}


def _connect(path):
    db=sqlite3.connect(str(path), timeout=20)
    db.row_factory=sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA temp_store=MEMORY")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS artifact(
            path TEXT PRIMARY KEY, mtime INTEGER NOT NULL, size INTEGER NOT NULL,
            digest TEXT NOT NULL, error TEXT, method TEXT
        );
        CREATE TABLE IF NOT EXISTS observation(
            id INTEGER PRIMARY KEY, artifact TEXT NOT NULL REFERENCES artifact(path) ON DELETE CASCADE,
            kind TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL,
            text TEXT NOT NULL, data TEXT NOT NULL, identity TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS observation_time ON observation(start,end);
        CREATE INDEX IF NOT EXISTS observation_kind_time ON observation(kind,start,end);
        CREATE INDEX IF NOT EXISTS observation_artifact ON observation(artifact);
        CREATE INDEX IF NOT EXISTS observation_identity ON observation(identity);
        CREATE TABLE IF NOT EXISTS semantic_vector(
            model TEXT NOT NULL, content TEXT NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(model,content)
        );
        CREATE TABLE IF NOT EXISTS clip_score(
            model TEXT NOT NULL, content TEXT NOT NULL, query TEXT NOT NULL,
            score REAL NOT NULL, PRIMARY KEY(model,content,query)
        );
        CREATE TABLE IF NOT EXISTS coverage(
            artifact TEXT NOT NULL REFERENCES artifact(path) ON DELETE CASCADE,
            kind TEXT NOT NULL,start REAL NOT NULL,end REAL NOT NULL,
            mode TEXT NOT NULL, step REAL
        );
    """)
    try:
        existing=db.execute("SELECT 1 FROM sqlite_master WHERE name='observation_fts'").fetchone()
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS observation_fts USING fts5(text, content='observation', content_rowid='id', tokenize='trigram')")
        db.executescript("""
            CREATE TRIGGER IF NOT EXISTS obs_insert AFTER INSERT ON observation BEGIN
                INSERT INTO observation_fts(rowid,text) VALUES(new.id,new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS obs_delete AFTER DELETE ON observation BEGIN
                INSERT INTO observation_fts(observation_fts,rowid,text) VALUES('delete',old.id,old.text);
            END;
        """)
        if not existing:
            db.execute("INSERT INTO observation_fts(observation_fts) VALUES('rebuild')")
        fts=True
    except sqlite3.OperationalError:
        # Some Python distributions do not ship FTS5/trigram.
        fts=False
    if db.execute("PRAGMA user_version").fetchone()[0]!=10:
        # The index is disposable. Rebuild when observation grouping changes.
        db.execute("DELETE FROM artifact")
        db.execute("PRAGMA user_version=10")
    db.commit()
    return db,fts


def _files(directory):
    """Only consume recognized generated evidence; never index arbitrary user files."""
    import os
    for current,dirs,names in os.walk(directory,followlinks=False):
        parent=Path(current)
        dirs[:]=[n for n in dirs if cache.known_dir((parent/n).relative_to(directory).parts)
                 and cache._safe_dir(parent/n)]
        for name in names:
            p=parent/name
            parts=p.relative_to(directory).parts
            if not cache.classify(parts) or not cache._safe_chain(directory,p):
                continue
            first=parts[0]
            if first=="frames" and re.fullmatch(r"\d{12}-\d{3,4}\.jpg",name):
                # Legacy JPEG without a timestamp sidecar.
                if not p.with_suffix(".json").is_file():
                    yield p
            elif first=="frames" and re.fullmatch(r"\d{12}-\d{3,4}\.json",name):
                if cache._safe_chain(directory,p.with_suffix(".jpg")):
                    yield p
            elif first.startswith("transcript-") and name=="segments.json":
                yield p
            elif first.startswith("diarization-") and name in ("segments.json","speaker_activity.json"):
                yield p
            elif first=="sense" and (name=="sense.json" or re.fullmatch(r"words-[0-9a-f]{16}\.json",name)):
                yield p
            elif first=="visual" and name=="manifest.json":
                yield p
            elif first=="audio-window" and name in ("manifest.json","audio-timing.json","sound-events.json"):
                yield p
            elif first=="audio-sources" and name=="manifest.json":
                yield p
            elif first in ("audio-window","audio-sources") and re.fullmatch(r"voice-detail-[0-9a-f]{16}\.json",name):
                yield p
            elif first=="observations" and re.fullmatch(r"(?:scenes|ocr)-[0-9a-f]{16}\.json",name):
                yield p


def _read(path):
    # Metadata files are small; never load media blobs into the index.
    if path.suffix==".jpg":
        return None, ""
    raw=path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), hashlib.sha256(raw).hexdigest()


def _relative_asset(directory,value):
    if not isinstance(value,str):
        return None
    try:
        p=Path(value)
        if not p.is_absolute():
            return None
        relative=p.relative_to(directory)
        if cache.classify(relative.parts):
            return relative.as_posix()
    except (ValueError,OSError):
        pass
    return None


class Extractor:
    def __init__(self,directory,path,data):
        self.directory=directory
        self.path=path
        self.data=data
        self.rows=[]
        self.coverage=[]
        self.method=None
        self.audio_timing=None
        self.audio_basis="legacy_or_unverified_audio_clock"

    def add(self,kind,start,end=None,text="",_identity=None,**data):
        a,b=_numeric(start),_numeric(end if end is not None else start)
        if a is None or b is None or b<a:
            return
        # Exact copies are grouped on lookup. Distinct models, roles, time
        # boundaries or measurements remain separate evidence.
        payload={k:v for k,v in data.items() if v is not None}
        if kind in ("speech","speaker","speech_activity","sound","acoustic"):
            payload.setdefault("audio_timestamp_basis",self.audio_basis)
            if self.audio_timing:
                payload["intersects_missing_audio"]=any(x<b and y>a for x,y in self.audio_timing.get("missing_ranges",[]))
        encoded=_json(payload)
        # Group identical utterances, preserving differing speaker/confidence
        # hypotheses as variants rather than repeating the same words.
        identity=_identity or hashlib.sha256(_json([kind,round(a,6),round(b,6),text,
                                      {} if kind=="speech" else payload]).encode()).hexdigest()[:32]
        self.rows.append((kind,a,b,str(text or ""),encoded,identity))

    def span(self,kind,start,end,mode,step=None):
        a,b=_numeric(start),_numeric(end)
        if a is not None and b is not None and a<=b:
            self.coverage.append((kind,a,b,mode,_numeric(step)))

    def frame(self,row,kind="frame"):
        t=_time(row,"actual_time")
        actual=t is not None
        if t is None:
            t=_time(row,"time")
        asset=_relative_asset(self.directory,row.get("path"))
        self.add(kind,t,asset=asset,timestamp_basis="decoded_pts" if actual else "requested_only",
                 **_payload(row,("pts","time_base","width","height","native_crop_size","source_crop_pixels")))
        self.span(kind,t,t,"sample")

    def speech(self,row):
        self.add("speech",row.get("start"),row.get("end"),row.get("text",""),
                 **_payload(row,("speaker","source_speaker_id","avg_logprob","speaker_coverage","no_speech_prob","audio_timestamp_basis")))

    def speaker(self,row):
        # Anonymous labels from different diarization runs cannot be merged
        # into one identity just because both use the label SPEAKER_01.
        scope=self.path.relative_to(self.directory).parent.as_posix()
        text=" ".join(x for x in (row.get("speaker"),row.get("source_speaker_id")) if x)
        self.add("speaker",row.get("start"),row.get("end"),text,
                 speaker_scope=scope,
                 **_payload(row,("speaker","acoustic_margin","audio_timestamp_basis",
                                 "source_speaker_id","speaker_continuity_status",
                                 "speaker_continuity_cosine","speaker_continuity_candidates")))

    def scene(self,row):
        self.add("scene",row.get("start"),row.get("end"),
                 sample_time=row.get("sample_time"),boundary_candidate=True)
        self.span("scene",row.get("start"),row.get("end"),"scan")

    def ocr(self,row,roi):
        t=_time(row,"actual_time")
        actual=t is not None
        if t is None:
            t=_time(row,"time")
        for line in row.get("lines",[]):
            self.add("ocr",t,text=line.get("text",""),score=line.get("score"),
                     polygon_normalized=line.get("polygon_normalized"),
                     asset=_relative_asset(self.directory,row.get("path")),
                     roi=roi,timestamp_basis="decoded_pts" if actual else "requested_only")
        self.span("ocr",t,t,"sample")

    def read(self):
        d=self.data
        parts=self.path.relative_to(self.directory).parts
        name=parts[-1]
        first=parts[0]
        audio_meta=d if isinstance(d,dict) else None
        if name=="segments.json" or name=="speaker_activity.json":
            # Full ASR/diarization JSON arrays carry timing in their
            # companion metadata, rather than duplicating it in every row.
            companions=[self.path.parent/"manifest.json",self.path.parent/"diarization.json",
                        self.path.parent.parent/"diarization.json"]
            for p in companions:
                if cache._safe_chain(self.directory,p):
                    try:
                        candidate=vr.load_json(p)
                        if isinstance(candidate,dict) and (candidate.get("audio_timing") or candidate.get("method")):
                            audio_meta=candidate
                            break
                    except (ValueError,OSError):
                        pass
        if audio_meta:
            self.audio_timing=audio_meta if name=="audio-timing.json" else audio_meta.get("audio_timing")
            if self.audio_timing and self.audio_timing.get("timestamp_basis")=="decoded_audio_pts_grid":
                self.audio_basis=self.audio_timing["timestamp_basis"]
            elif first.startswith("transcript-") and audio_meta.get("method") in ("manual","automatic","subtitles","automatic_captions"):
                self.audio_basis="platform_caption_clock"
        if first=="audio-window" and name=="audio-timing.json":
            self.method="audio_pts_grid"
            for a,b in d.get("observed_ranges",[]):
                self.span("acoustic",a,b,"decoded_audio_samples")
            for a,b in d.get("missing_ranges",[]):
                self.add("acoustic",a,b,"missing_audio_timestamp_range",
                         measurement="zero_filled_missing_audio",observed=False)
            return
        if first=="audio-window" and name=="sound-events.json":
            self.method="band_energy_excursion"
            for row in d.get("events",[]):
                self.add("acoustic",row.get("start"),row.get("end"),"audio_activity_candidate",
                         measurement="band_energy_excursion",**_payload(row,(
                         "channel","bands_hz","peak_time","peak_dbfs","above_floor_db",
                         "onset_bracket","offset_bracket","start_censored","end_censored","block_seconds")))
            return
        if first=="frames":
            ms=int(name.split("-")[0])
            p=self.path.with_suffix(".jpg")
            row={**(d or {}),"time":ms/1000,"path":str(p)}
            self.frame(row)
            self.method=(d or {}).get("decoder","legacy-cache")
        elif name=="segments.json" or re.fullmatch(r"words-[0-9a-f]{16}\.json",name):
            for row in d:
                self.speech(row)
            if d:
                self.span("speech",min(r["start"] for r in d),max(r["end"] for r in d),"evidence_extent")
            self.method="aligned_transcript" if first.startswith("diarization-") else "transcript"
        elif name=="speaker_activity.json":
            for row in d:
                self.speaker(row)
            if d:
                self.span("speaker",min(r["start"] for r in d),max(r["end"] for r in d),"evidence_extent")
            self.method="speaker_diarization"
        elif name=="sense.json":
            self.method="sensory_window"
            for window in d.get("windows",[]):
                a,b=window.get("start"),window.get("end")
                for row in window.get("transcript",[]):
                    self.speech({**row,"audio_timestamp_basis":d.get("speech_timestamp_basis","provided_or_unverified_timestamps")})
                for row in window.get("speaker_activity",[]):
                    self.speaker({**row,"audio_timestamp_basis":"provided_or_unverified_timestamps"})
                for row in window.get("speech_activity",[]):
                    self.add("speech_activity",row["start"],row["end"])
                if d.get("acoustic_trace"):
                    self.span("speech_activity",a,b,"vad_window")
                if window.get("acoustic"):
                    self.add("acoustic",a,b,**window["acoustic"])
                    self.span("acoustic",a,b,"window")
                events=window.get("audio_events")
                if isinstance(events,dict):
                    ca,cb=events.get("context_start"),events.get("context_end")
                    for row in events.get("candidates",[]):
                        self.add("sound",ca,cb,row.get("label",""),score=row.get("score"),
                                 score_scope="clip_classification")
                    self.span("sound",ca,cb,"classifier_window")
            # Frame records are indexed separately from their sidecars; avoid
            # stale paths from a sensory manifest after media eviction.
        elif isinstance(d,dict) and d.get("kind")=="voice_detail":
            self.method="word_aligned_voice_detail"
            common={"source_stem":d.get("source_stem"),"estimated_source":d.get("estimated_source"),
                    "asset":_relative_asset(self.directory,d.get("audio_clip"))}
            for row in d.get("speech",[]):
                self.add("speech",row.get("start"),row.get("end"),row.get("text",""),
                         **common,**_payload(row,("avg_logprob","no_speech_prob")))
            if "recognition" in d:
                self.span("speech",d.get("start"),d.get("end"),"voice_detail")
            detail=d.get("prosody")
            if detail:
                for word in detail.get("words",[]):
                    self.add("acoustic",word.get("start"),word.get("end"),word.get("text",""),
                             measurement="word_prosody",**common,
                             **_payload(word,("duration","rms_dbfs","relative_level_db","median_f0_hz",
                                             "pitch_offset_semitones","gap_before_seconds","asr_probability","voiced_frames")))
                for pause in detail.get("pause_intervals",[]):
                    self.add("acoustic",pause.get("start"),pause.get("end"),"speech_pause_candidate",
                             measurement="vad_gap",**common,duration=pause.get("duration"))
                self.span("acoustic",d.get("start"),d.get("end"),"word_aligned_voice_detail")
        elif first=="audio-sources" and isinstance(d,dict):
            # Ignore older, unvalidated raw-forward audio estimates.
            if d.get("schema")!=2 or d.get("status")!="estimated":
                return
            self.method=(d.get("model") or {}).get("method","source_separation")
            for stem in d.get("stems",[]):
                label=stem.get("label")
                self.add("acoustic",stem.get("start"),stem.get("end"),"estimated_audio_source "+str(label),
                         source_stem=label,estimated_source=True,
                         asset=_relative_asset(self.directory,stem.get("path")),
                         **_payload(stem,("rms_dbfs","peak_dbfs","median_f0_hz","f0_p10_hz","f0_p90_hz","sample_rate")))
                self.span("acoustic",stem.get("start"),stem.get("end"),"estimated_source_window")
                for row in stem.get("speech_activity",[]):
                    self.add("speech_activity",row.get("start"),row.get("end"),
                             source_stem=label,estimated_source=True)
        elif first=="audio-window" and isinstance(d,dict) and d.get("kind")=="audio_search_excerpt":
            # Excerpts returned by a semantic search are ordinary reusable
            # evidence, not just transient ranking results. No new coverage
            # is inferred and their scores do not become sound labels.
            p=self.path.parent/"source-audio.wav"
            a,b=_numeric(d.get("start")),_numeric(d.get("end"))
            if a is not None and b is not None and b>a and d.get("audio_clip")==str(p):
                ident=hashlib.sha256(json.dumps(["sound-clip",a,b,str(p)]).encode()).hexdigest()[:32]
                self.method="derived_pcm_excerpt"
                self.add("sound",a,b,_identity=ident,
                         asset=_relative_asset(self.directory,str(p)),
                         measurement="derived_audio_excerpt",audio_timestamp_basis=d.get("timestamp_basis"),
                         sample_rate=d.get("sample_rate"),channels=d.get("channels"),
                         audio_clip_source_start=a)
        elif first=="audio-window" and isinstance(d,dict):
            self.method="scoped_audio"
            a,b=d.get("start"),d.get("end")
            if "probe" in d:
                p=d["probe"]
                self.add("acoustic",a,b,**_payload(p,("rms_dbfs","peak_dbfs","near_silent")))
                self.span("acoustic",a,b,"window")
                precision=p.get("precision") or {}
                for level in precision.get("levels",[]):
                    self.add("acoustic",level.get("start"),level.get("end"),
                             resolution_seconds=precision.get("coarse_step"),
                             **_payload(level,("rms_dbfs","peak_dbfs")))
                for region in precision.get("refined",[]):
                    # Fine-grained measurements remain available in the
                    # authoritative manifest without flooding search results.
                    self.span("acoustic",region.get("start"),region.get("end"),
                              "refined_measurement",region.get("step"))
                if precision.get("fine_levels"):
                    if self.audio_timing:
                        for a,b in self.audio_timing.get("observed_ranges",[]):
                            self.span("acoustic",a,b,"continuous_pcm_scan",precision.get("fine_step"))
                    else:
                        self.span("acoustic",precision.get("observed_start"),precision.get("observed_end"),
                                  "legacy_pcm_scan",precision.get("fine_step"))
                for event in precision.get("events",[]):
                    reasons=event.get("reasons",[])
                    self.add("acoustic",event.get("start"),event.get("end"),
                             "audio_change_candidate "+" ".join(reasons),
                             measurement="level_peak_spectral_change",
                             **_payload(event,("peak_time","score","reasons","peak_dbfs","rms_dbfs","spectral_flux")))
            if "vad" in d:
                for row in d["vad"].get("rows",[]):
                    self.add("speech_activity",row["start"],row["end"])
                self.span("speech_activity",a,b,"vad_window")
            if "speech" in d:
                for row in d["speech"].get("rows",[]):
                    basis="platform_caption_clock" if d["speech"].get("method") in ("subtitles","automatic_captions") else self.audio_basis
                    self.speech({**row,"audio_timestamp_basis":basis})
                self.span("speech",a,b,"transcribed_window")
            if "speakers" in d:
                for row in d["speakers"].get("rows",[]):
                    self.speaker(row)
                for row in d["speakers"].get("aligned_speech",[]):
                    self.speech(row)
                self.span("speaker",a,b,"diarized_window")
            for events in d.get("sound",[]):
                ca,cb=events.get("context_start"),events.get("context_end")
                for row in events.get("candidates",[]):
                    self.add("sound",ca,cb,row.get("label",""),score=row.get("score"),
                             score_scope="clip_classification")
                self.span("sound",ca,cb,"classifier_window")
        elif isinstance(d,dict):
            self.method=d.get("method") or d.get("kind")
            if "scenes" in d:
                for row in d["scenes"]:
                    self.scene(row)
            if d.get("kind")=="ocr":
                for row in d.get("frames",[]):
                    self.ocr(row,d.get("roi"))
            elif d.get("kind")=="crop":
                for row in d.get("frames",[]):
                    self.frame(row,"crop")
            elif d.get("kind")=="native_frames":
                for row in d.get("frames",[]):
                    self.frame(row,"crop" if d.get("roi") is not None else "frame")
            elif d.get("kind")=="objects":
                for obj in d.get("objects",[]):
                    self.add("object",obj.get("first_seen"),text=obj.get("object_id",""),
                             object_id=obj.get("object_id"),series=d.get("series"),
                             asset=_relative_asset(self.directory,obj.get("asset")),
                             roi=obj.get("first_roi"),coordinate_space=d.get("coordinate_space"),
                             observation_roi=d.get("roi"),
                             **_payload(obj,("proposal_score","identity_basis","observed_samples","last_seen","appearance_link")))
                for row in d.get("trajectory",[]):
                    self.add("track",row.get("time"),text=row.get("object_id",""),
                             series=d.get("series"),coordinate_space=d.get("coordinate_space"),
                             observation_roi=d.get("roi"),
                             **_payload(row,("object_id","status","roi","centroid",
                                             "mask_area_fraction","object_score_logit","appearance_link",
                                             "contact_candidates","needs_reconfirmation","mask_contours_normalized")))
                if d.get("last_frame_time") is not None:
                    sampling=d.get("sampling",{})
                    self.span("track",d.get("first_frame_time",d.get("start")),d.get("last_frame_time"),sampling.get("mode","automatic_mask_samples"),sampling.get("max_tracked_gap_seconds",d.get("sample_step")))
                for t in (d.get("shot_scan") or {}).get("boundaries",[]):
                    self.add("scene",t,text="shot_boundary_candidate",boundary_candidate=True)
            elif d.get("kind") in ("preview","sequence"):
                frame_kind="crop" if d.get("roi") is not None else "frame"
                if d.get("observation_mode")=="continuous_change_scan" or d.get("kind")=="sequence":
                    self.method="native_frame_change_scan"
                    for row in d.get("frames",[]):
                        self.frame(row,frame_kind)
                    scan=d.get("scan") or {}
                    last=scan.get("last_frame_end")
                    if last is None:
                        last=scan.get("last_frame")
                    if last is not None and d.get("end") is not None:
                        last=min(last,d["end"])
                    self.span(frame_kind,scan.get("first_frame"),last,
                              "native_low_resolution_scan" if scan.get("complete") else "partial_native_scan")
                    from temporal_evidence import candidate_windows
                    for clip in candidate_windows(d):
                        self.add("clip",clip["start"],clip["end"],
                                 measurement="ordered_clip_candidate",reason=clip["reason"],
                                 roi=d.get("roi"),scan_complete=bool(scan.get("complete")))
                    for step in d.get("motion_steps",[]):
                        self.add("motion",step.get("start"),step.get("end"),
                                 "ordered_flow_measurement",measurement="signed_sample_flow",
                                 roi=d.get("roi"),
                                 **_payload(step,("mean_dx_fraction","mean_dy_fraction",
                                                "p90_displacement_fraction","flow_grid_xy")))
                    assets={row.get("presentation_time"):row.get("path") for row in d.get("frames",[])}
                    for event in d.get("change_events",[]):
                        self.add("motion",event.get("start"),event.get("end"),"appearance_change_candidate",
                                 measurement="native_frame_color_difference",
                                 roi=d.get("roi"),coordinate_space="selected_region" if d.get("roi") is not None else "display_frame",
                                 asset=_relative_asset(self.directory,assets.get(event.get("peak_presentation_time"))),
                                 **_payload(event,("peak_time","peak_before_time","first_change_time","peak_pts",
                                                  "time_base","peak_presentation_time","score","region","trigger",
                                                  "adjacent_mean","adjacent_local","cumulative_mean","cumulative_local")))
                else:
                    for t in d.get("sampled_times",[]):
                        self.span(frame_kind,t,t,"low_resolution_probe")
            elif d.get("kind")=="motion":
                for row in d.get("intervals",[]):
                    self.add("motion",row.get("start"),row.get("end"),row.get("status",""),
                             roi=d.get("roi"),coordinate_space=d.get("coordinate_space"),
                             **_payload(row,("motion_fraction","raw_flow_p90_px","residual_flow_p90_px",
                                             "region_basis","regions","global_transform")))
                    self.span("motion",row.get("start"),row.get("end"),"sample_pair",d.get("requested_step"))
            elif d.get("kind")=="track":
                for row in d.get("trajectory",[]):
                    self.add("track",row.get("time"),text=row.get("status",""),
                             **_payload(row,("roi","centroid","mask_area_fraction","object_score_logit",
                                             "status","mask_contours_normalized",
                                             "identity_basis","needs_reconfirmation","reidentification",
                                             "reference_appearance_cosine")))
                self.span("track",d.get("observed_first"),d.get("observed_last"),"sampled",d.get("requested_step"))
                for t in (d.get("shot_scan") or {}).get("boundaries",[]):
                    self.add("scene",t,text="shot_boundary_candidate",boundary_candidate=True)
        # Repeated rows inside adjacent sense windows must not multiply.
        self.rows=list(dict.fromkeys(self.rows))
        self.coverage=list(dict.fromkeys(self.coverage))


def refresh(directory,db):
    existing={r["path"]:r for r in db.execute("SELECT * FROM artifact")}
    seen=set()
    changed=0
    removed=0
    unchanged=0
    with db:
        for p in _files(directory):
            rel=p.relative_to(directory).as_posix()
            seen.add(rel)
            st=p.stat()
            old=existing.get(rel)
            if old and old["mtime"]==st.st_mtime_ns and old["size"]==st.st_size:
                unchanged+=1
                continue
            try:
                data,digest=_read(p)
                if old and old["digest"]==digest and old["error"] is None:
                    db.execute("UPDATE artifact SET mtime=?,size=? WHERE path=?",(st.st_mtime_ns,st.st_size,rel))
                    unchanged+=1
                    continue
                x=Extractor(directory,p,data)
                x.read()
                error=None
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                x=None
                digest=""
                error=str(exc)[:240]
            db.execute("DELETE FROM artifact WHERE path=?",(rel,))
            db.execute("INSERT INTO artifact VALUES(?,?,?,?,?,?)",
                       (rel,st.st_mtime_ns,st.st_size,digest,error,x.method if x else None))
            if x:
                db.executemany("INSERT INTO observation(artifact,kind,start,end,text,data,identity) VALUES(?,?,?,?,?,?,?)",
                               [(rel,*row) for row in x.rows])
                db.executemany("INSERT INTO coverage(artifact,kind,start,end,mode,step) VALUES(?,?,?,?,?,?)",
                               [(rel,*row) for row in x.coverage])
            changed+=1
        for rel in existing.keys()-seen:
            db.execute("DELETE FROM artifact WHERE path=?",(rel,))
            removed+=1
    return {"updated_artifacts":changed,"unchanged_artifacts":unchanged,"removed_artifacts":removed}


def _coverage(db,start,end):
    """Consolidate actual observed extents; sampled ranges are never continuous coverage."""
    rows=db.execute("SELECT kind,start,end,mode,step FROM coverage WHERE end>=? AND start<=? ORDER BY kind,mode,start,end",(start,end))
    by={}
    for r in rows:
        key=(r["kind"],r["mode"],r["step"])
        group=by.setdefault(key,[])
        a,b=max(start,r["start"]),min(end,r["end"])
        if group and a<=group[-1][1]+1e-6 and r["mode"]!="sample":
            group[-1][1]=max(group[-1][1],b)
        elif not group or group[-1]!=[a,b]:
            group.append([a,b])
    result=[]
    for (kind,mode,step),ranges in by.items():
        result.append({"kind":kind,"mode":mode,"step":step,"range_count":len(ranges),
                       "ranges":ranges[:24],"truncated":len(ranges)>24})
    return result


def lookup(source,start=0,end=None,query=None,kind=None,limit=60,offset=0,cache_dir=None,
           reference=None):
    a=_numeric(start)
    b=_numeric(end) if end is not None else 7*86400
    if a is None or b is None or not 0<=a<=b or not 1<=limit<=200 or offset<0:
        raise vr.VideoError("Invalid timeline interval or page.")
    if reference is not None:
        if kind not in (None,"clip","sound") or query or not isinstance(reference,(list,tuple)) or len(reference)!=2:
            raise vr.VideoError("Use a reference time interval for clip or sound retrieval, without a text query.")
        lo,hi=map(_numeric,reference)
        max_reference=10 if kind=="sound" else 12
        if lo is None or hi is None or not 0<=lo<hi<=7*86400 or hi-lo>max_reference:
            raise vr.VideoError(f"Reference interval must be nonempty and at most {max_reference} seconds.")
        reference=[lo,hi]
        kind=kind or "clip"
    if kind is not None and kind not in KINDS:
        raise vr.VideoError("Unknown evidence kind: "+str(kind))
    src,local,directory=vr.source_cache(source,vr.cache_root(cache_dir))
    from audio_clock import describe_source
    clock=describe_source(src,local,directory)
    path=directory/DB_NAME
    if path.exists() and not cache._safe_chain(directory,path):
        raise vr.VideoError("Unsafe timeline database path.")
    db,fts=_connect(path)
    with closing(db):
        maintenance=refresh(directory,db)
        q=str(query).strip() if query is not None else ""
        if len(q)>200:
            raise vr.VideoError("Search term must be at most 200 characters.")
        raw_sound=kind=="sound" and (reference is not None or bool(q) and not re.fullmatch(
            r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|voice:[0-9a-f]{16}|[0-9a-f]{12}:\d{4,}",q))
        if raw_sound:
            from audio_semantics import PAGE
            limit=min(limit,PAGE)
        if kind=="clip" and (q or reference is not None):
            from temporal_evidence import search
            from semantic_retrieval import associate
            semantic=search(db,src,directory,a,b,q,reference,offset,limit)
            clip_coverage=semantic["coverage"]["clip"]
            matches=semantic["clip_matches"]
            associations=associate(db,directory,matches,a,b)
            errors=[dict(r) for r in db.execute("SELECT path,error FROM artifact WHERE error IS NOT NULL LIMIT 10")]
            cache.touch(path)
            return {"source":src,"cache_directory":str(directory),"start":a,"end":end,
                    "audio_video_clock":clock,
                    "kind":"clip","query":q or None,"reference":reference,"offset":offset,
                    "observations":[],"total":0,"candidate_total":clip_coverage["eligible_clips"],
                    "next_offset":clip_coverage["next_offset"],"semantic":semantic,
                    "associations":associations,"index_update":maintenance,"index_errors":errors,
                    "note":"Clip candidates are ranked by video-text similarity or ordered visual/motion distance. Scores are not confirmed action labels. Offset pages the candidate set, not a global ranked list; compare results across pages."}
        filters=["o.end>=?","o.start<=?"]
        params=[a,b]
        if kind=="sound" and reference is not None:
            filters.append("0") # Audio-to-audio retrieval does not imply label matches.
        if kind:
            filters.append("o.kind=?")
            params.append(kind)
        else:
            # Overlapping multi-scale clip proposals should not flood the
            # ordinary speech/frame/measurement timeline.
            filters.append("o.kind<>'clip'")
        if q:
            if re.fullmatch(r"voice:[0-9a-f]{16}|[0-9a-f]{12}:\d{4,}",q):
                # Exact anonymous source/track IDs also find related variants
                # and aligned speech; no embedding inference is needed.
                filters.append("(instr(o.text,?)>0 OR instr(o.data,?)>0)")
                params.extend([q,_json(q)])
            elif fts and len(q)>=3:
                filters.append("o.id IN (SELECT rowid FROM observation_fts WHERE observation_fts MATCH ?)")
                params.append('"'+q.replace('"','""')+'"')
            else:
                filters.append("instr(lower(o.text),lower(?))>0")
                params.append(q)
        where=" AND ".join(filters)
        total=db.execute("SELECT count(DISTINCT o.identity) FROM observation o WHERE "+where,params).fetchone()[0]
        records=db.execute("SELECT min(o.id) AS id,o.kind,o.start,o.end,o.text,o.data,o.identity,"
                           "group_concat(o.artifact,char(10)) AS sources FROM observation o WHERE "+where+
                           " GROUP BY o.identity ORDER BY o.start,o.end,o.kind,id LIMIT ? OFFSET ?",
                           [*params,limit,offset]).fetchall()
        rows=[]
        provenance={}
        for r in records:
            data=json.loads(r["data"])
            asset=data.get("asset")
            if asset:
                p=directory/asset
                data["asset"]=str(p) if cache._safe_chain(directory,p) else None
                data["asset_available"]=data["asset"] is not None
                if data["asset"]:
                    cache.touch(p)
            sources=sorted(set(r["sources"].split("\n")))
            # Touch only actual requested evidence, not everything in the DB.
            for s in sources:
                cache.touch(directory/s)
                if s not in provenance:
                    record=db.execute("SELECT method FROM artifact WHERE path=?",(s,)).fetchone()
                    provenance[s]={"method":record[0] if record else None}
            if r["kind"]=="speech":
                data={}
                variants={}
                for v in db.execute("SELECT data,artifact FROM observation WHERE identity=?",(r["identity"],)):
                    variants.setdefault(v["data"],set()).add(v["artifact"])
                data["variants"]=[{**json.loads(v),"sources":sorted(paths)}
                                  for v,paths in variants.items()]
            rows.append({"id":r["identity"],"kind":r["kind"],"start":r["start"],"end":r["end"],
                         **({"text":r["text"]} if r["text"] else {}),**data,
                         "sources":sources})
        counts={r[0]:r[1] for r in db.execute("SELECT kind,count(DISTINCT identity) FROM observation GROUP BY kind")}
        range_counts={r[0]:r[1] for r in db.execute("SELECT kind,count(DISTINCT identity) FROM observation WHERE end>=? AND start<=? GROUP BY kind",(a,b))}
        coverage=_coverage(db,a,b)
        errors=[dict(r) for r in db.execute("SELECT path,error FROM artifact WHERE error IS NOT NULL LIMIT 10")]
        from semantic_retrieval import search,associate
        semantic=search(db,directory,a,b,q,kind,{r["id"] for r in rows}) if q and offset==0 else None
        if raw_sound:
            from audio_semantics import search as search_audio
            audio=search_audio(db,src,local,directory,a,b,q,reference,offset,limit)
            if semantic is None:
                semantic={"text_matches":[],"image_matches":[],"coverage":{},"warnings":[]}
            semantic["audio_matches"]=audio["audio_matches"]
            semantic["coverage"].update(audio["coverage"])
            semantic["warnings"].extend(audio["warnings"])
        anchors=list(rows)
        if semantic:
            # Keep semantic candidates distinct from exact matches. Interleave
            # text and image candidates so neither modality monopolizes context.
            from itertools import zip_longest
            for pair in zip_longest(semantic["text_matches"],semantic["image_matches"]):
                anchors.extend(r for r in pair if r is not None)
        if not q:
            anchors=[r for r in anchors if r["kind"] in ("motion","sound","speech","track")
                     or r.get("measurement")=="level_peak_spectral_change"]
        associations=associate(db,directory,anchors,a,b) if kind is None and (q or b-a<=60) else []
    cache.touch(path)
    next_offset=offset+limit if offset+limit<total else None
    if raw_sound:
        more=semantic["coverage"]["audio"].get("next_offset")
        if more is not None:
            next_offset=more if next_offset is None else min(next_offset,more)
    return {"source":src,"cache_directory":str(directory),"start":a,"end":end,"query":q or None,"kind":kind,
            "audio_video_clock":clock,
            "counts":counts,"range_counts":range_counts,"coverage":coverage,"total":total,"offset":offset,
            "next_offset":next_offset,"observations":rows,
            "provenance":provenance,"index_update":maintenance,"index_errors":errors,
            **({"semantic":semantic} if semantic is not None else {}),
            **({"reference":reference} if reference is not None else {}),
            **({"associations":associations} if associations else {}),
            "note":"Index of retained evidence only. Exact matches and model-ranked semantic candidates are distinct. Associations express nearby nominal source times, not established synchronization, identity or causation. Coverage describes observation extents or samples, not proven absence. Audio-event scores describe classifier windows."}
