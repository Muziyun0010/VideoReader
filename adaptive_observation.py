"""Scope-aware observation dispatcher: cheap evidence first, specialist engines on demand."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import wave

import video_reader as vr

from audio_sources import FOCUSES as SOURCE_FOCUSES

FOCUSES=("auto","visual","audio","speech","sound","text","motion","sequence","objects","speakers","prosody")+SOURCE_FOCUSES
AUDIO=("auto","audio","speech","sound","speakers","prosody")+SOURCE_FOCUSES
VISUAL=("auto","visual","text","motion","sequence","objects")


def _key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True).encode()).hexdigest()[:16]


def _metadata(src,local,directory,cookiefile,focus):
    meta=vr.metadata(src,local,directory,cookiefile)
    needed=["has_audio","has_video"] if focus=="auto" else ["has_audio" if focus in AUDIO else "has_video"]
    if any(k not in meta for k in needed) or "duration" not in meta:
        if local:
            meta=vr.metadata(src,local,directory,cookiefile,refresh=True)
        else:
            # Older caches lack stream flags; use known cached media before
            # re-contacting the extractor. Presence of one track does not imply
            # absence of the other.
            import av
            for k,kind in (("has_audio","audio"),("has_video","video")):
                if k not in needed or k in meta:
                    continue
                for p in directory.glob(kind+".*"):
                    if not p.is_file() or p.suffix in (".part",".ytdl",".tmp"):
                        continue
                    try:
                        with av.open(str(p)) as c:
                            meta[k]=bool(c.streams.audio if kind=="audio" else c.streams.video)
                            if c.duration is not None and "duration" not in meta:
                                meta["duration"]=float(c.duration/av.time_base)
                        break
                    except (OSError,ValueError):
                        pass
            if any(k not in meta for k in needed) or "duration" not in meta:
                meta=vr.metadata(src,local,directory,cookiefile,refresh=True)
            else:
                vr.write_json(directory/"metadata.json",meta)
    return meta


def _scope(meta,start,end):
    duration=meta.get("duration")
    point=start is not None and end is None
    a=float(start) if start is not None else 0.
    b=float(end) if end is not None else a if point else duration
    if b is None:
        raise vr.VideoError("Media duration is unknown; specify a time range.")
    b=float(b)
    if not all(math.isfinite(t) for t in (a,b)) or a<0 or b<a or b>7*86400:
        raise vr.VideoError("Invalid observation time range.")
    if duration is not None and (a>=duration or b>duration+1e-3):
        raise vr.VideoError("Requested scope is outside the source duration.")
    return a,b


def _windows(a,b,focus):
    if a==b:
        return [],None
    # No holes in the cheap audio scan. Each chunk is bounded for memory and
    # recognition, and long observations explicitly continue on the next page.
    stop=min(b,a+120)
    out=[]
    t=a
    while t<stop-1e-7:
        end=min(t+30,stop)
        out.append((t,end))
        t=end
    return out,stop if stop<b else None


def _audio_folder(directory,a,b):
    folder=directory/"audio-window"/_key(["pcm-pts-v1",float(a),float(b)])
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def _clip(src,local,directory,a,b,cookiefile):
    import audio_clock
    folder=_audio_folder(directory,a,b)
    hit=audio_clock.read_clip(folder,a,b)
    if hit is None:
        hit=audio_clock.reuse_clip(src,local,directory,a,b,folder)
    if hit is None:
        media=vr.acquire_media(src,local,directory,"audio",cookiefile)
        hit=audio_clock.render_clip(media,a,b,folder)
    path,timing=hit
    info={k:timing[k] for k in ("start","end","sample_rate","channels","sample_count","sample_width_bytes")}
    info.update(audio_clip=str(path),audio_timing=timing)
    return folder,path,info


def _load_audio_manifest(folder,a,b):
    path=folder/"manifest.json"
    if path.is_file():
        try:
            d=vr.load_json(path)
            if d.get("start")==a and d.get("requested_end")==b and d.get("kind")=="audio_window":
                return d
        except (OSError,ValueError):
            pass
    return {"kind":"audio_window","start":a,"requested_end":b}


def _save_audio_manifest(folder,d):
    path=folder/"manifest.json"
    vr.write_json(path,d)
    vr.cache.touch(path)
    return str(path)


def _contained_transcript(directory,src,a,b,language):
    """Use authoritative full-transcript files only when scope can be preserved."""
    paths=sorted(directory.glob("transcript-*/manifest.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for path in paths:
        try:
            d=vr.load_json(path)
            if d.get("source")!=src or d.get("duration") is None or float(d["duration"])<b-1e-3:
                continue
            # Earlier ASR concatenated decoded samples, losing timestamp
            # gaps. Never substitute that clock for PTS-aligned recognition.
            if d.get("method") in ("faster-whisper","openai-whisper") and not d.get("audio_timing"):
                continue
            if language and d.get("language") and d["language"]!=language:
                continue
            segments=path.parent/"segments.json"
            if not vr.cache._safe_chain(directory,segments):
                continue
            result=[]
            crossing=False
            for r in vr.load_json(segments):
                if r["end"]<=a or r["start"]>=b:
                    continue
                if r["start"]>=a and r["end"]<=b:
                    result.append(r)
                elif r.get("words"):
                    words=[w for w in r["words"] if w["start"]>=a and w["end"]<=b]
                    if words:
                        result.append({**r,"start":words[0]["start"],"end":words[-1]["end"],
                                       "text":"".join(w["text"] for w in words).strip(),"words":words})
                else:
                    crossing=True
                    break
            if crossing:
                continue
            vr.cache.touch(path)
            vr.cache.touch(segments)
            return {"rows":result,"method":d.get("method","cached_transcript"),
                    "source_artifact":str(segments),"coverage":[a,b],"language":d.get("language")}
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return None


def _speech_activity(y,a,b):
    from faster_whisper.vad import VadOptions,get_speech_timestamps
    from media_evidence import SR
    return [{"start":max(a,a+s["start"]/SR),"end":min(b,a+s["end"]/SR)}
            for s in get_speech_timestamps(y,VadOptions(min_speech_duration_ms=100,
                min_silence_duration_ms=180,speech_pad_ms=30),sampling_rate=SR)]


def _audio_probe(path,start,end):
    from continuous_observation import audio_probe
    return audio_probe(path,start,end)


def _window_speakers(y,a,b,speakers=None):
    """Separate speakers within the decoded window, not the source recording."""
    import media_evidence as me
    seg,emb=me.sherpa_paths()
    if not (seg.is_file() and emb.is_file()):
        raise vr.VideoError("Local speaker separation model is unavailable.")
    rows,info=me.sherpa_diarize(y,seg,emb,speakers)
    if speakers is not None and 2<=speakers<=10:
        diagnostics=me.activity_diagnostics(rows,speakers)
        if diagnostics["requires_review"]:
            try:
                alternative,detail=me.embedding_diarize(y,rows,emb,speakers)
                check=me.activity_diagnostics(alternative,speakers)
                if not check["requires_review"] and detail.get("median_embedding_margin",0)>=.06:
                    rows,info=alternative,{**detail,"initial_diagnostics":diagnostics}
            except Exception as exc:
                info={**info,"recovery_error":str(exc)}
    info={**info,**me.activity_diagnostics(rows,speakers)}
    result=[{**r,"start":max(a,a+r["start"]),"end":min(b,a+r["end"])} for r in rows]
    return {"rows":[r for r in result if r["start"]<r["end"]],"info":info,
            "requested_speakers":speakers}


def scoped_speakers(source,start,end,cache_dir=None,speakers=None,cookiefile=None):
    """Reuse or compute anonymous speaker activity for a bounded audio excerpt."""
    import media_evidence as me
    src,local,directory=vr.source_cache(source,vr.cache_root(cache_dir))
    meta=_metadata(src,local,directory,cookiefile,"speakers")
    a,b=_scope(meta,start,end)
    if not 0<b-a<=30:
        raise vr.VideoError("Speaker observation window must be at most 30 seconds.")
    folder,path,clip=_clip(src,local,directory,a,b,cookiefile)
    d=_load_audio_manifest(folder,a,b)
    d.update(clip)
    cached=d.get("speakers")
    if cached is None or cached.get("requested_speakers")!=speakers:
        d["speakers"]=_window_speakers(me.decode(path),a,clip["end"],speakers)
    from speaker_continuity import enrich,public
    _,emb=me.sherpa_paths()
    if emb.is_file() and not d["speakers"].get("continuity"):
        try:
            d["speakers"],_=enrich(directory,folder,d["speakers"],me.decode(path),a,
                                   clip["end"],clip["audio_timing"],emb)
        except Exception as exc:
            d["speakers"]["continuity_warning"]=str(exc)
    _save_audio_manifest(folder,d)
    return public(d["speakers"])


def _audio_observe(src,local,directory,a,b,focus,language,cookiefile,tagger_holder):
    import numpy as np
    import media_evidence as me
    import sensory_window as sw
    folder,path,clip=_clip(src,local,directory,a,b,cookiefile)
    d=_load_audio_manifest(folder,a,b)
    d.update(clip)
    out={"start":a,"end":clip["end"],"audio_clip":str(path),
         "sample_rate":clip["sample_rate"],"channels":clip["channels"],
         "audio_timing":clip["audio_timing"],"performed":[],"reused":[],"warnings":[]}
    if not clip["audio_timing"]["complete"]:
        out["warnings"].append("Audio timestamp gaps or discontinuities: zero-filled intervals are not observed silence.")
    if not clip["audio_timing"]["observed_native_samples"]:
        out["status"]="no_decoded_audio_in_interval"
        out["manifest"]=_save_audio_manifest(folder,d)
        return out
    # No diarization, pitch, OCR, tracking or other specialist inference by default.
    samples=None
    def waveform():
        nonlocal samples
        if samples is None:
            samples=me.decode(path)
        return samples
    if d.get("probe",{}).get("version")!=2:
        d["probe"]=_audio_probe(path,a,clip["end"])
        out["performed"].append("audio_level")
    else:
        out["reused"].append("audio_level")
    out["level"]={k:v for k,v in d["probe"].items() if k!="precision"}
    precision=d["probe"]["precision"]
    if focus in ("audio","sound"):
        from audio_events import observe as observe_events
        try:
            events=observe_events(path,clip["audio_timing"])
            out["event_intervals"]={"count":len(events["events"]),
                "candidates":events["events"][:48],"manifest":str(folder/"sound-events.json"),
                "note":events["note"]}
        except Exception as e:
            out["warnings"].append("Acoustic interval localization unavailable: "+str(e))
    out["precision"]={"mode":"continuous_pcm_scan","coarse_step":precision["coarse_step"],
                       "fine_step":precision["fine_step"],"measured_blocks":len(precision["fine_levels"]),
                       "change_event_count":len(precision["events"]),
                       "refined_intervals":[{k:v for k,v in x.items() if k!="levels"}
                                            for x in precision["refined"]]}
    need_speech=focus in ("auto","audio","speech","speakers")
    if need_speech and not d["probe"]["near_silent"]:
        if "vad" not in d:
            try:
                d["vad"]={"rows":_speech_activity(waveform(),a,clip["end"])}
                out["performed"].append("speech_activity")
            except Exception as e:
                out["warnings"].append("VAD unavailable: "+str(e))
        else:
            out["reused"].append("speech_activity")
        if "vad" in d:
            out["speech_activity"]=d["vad"]["rows"]
    vad=d.get("vad")
    audible=not d["probe"]["near_silent"]
    speech_requested=focus in ("speech","speakers")
    do_speech=need_speech and audible and (speech_requested or vad is None or bool(vad["rows"]))
    def recognize_speech():
        # Word-level alignment is useful for a focused/short query, but a
        # coarse overview does not need to pay that cost on every long clip.
        precise=focus in ("speech","speakers") or b-a<=8
        speech_key=_key([language,vr.configured_model(),"scoped-speech-v2",precise])
        if d.get("speech",{}).get("key")==speech_key:
            out["reused"].append("speech")
        else:
            try:
                cached=_contained_transcript(directory,src,a,clip["end"],language)
                if cached is None:
                    rows,details=vr.transcribe(path,language=language,word_timestamps=precise)
                    for row in rows:
                        row["start"]=max(a,a+row["start"])
                        row["end"]=min(clip["end"],a+row["end"])
                        if row.get("words"):
                            row["words"]=[{**w,"start":max(a,a+w["start"]),
                                          "end":min(clip["end"],a+w["end"])}
                                          for w in row["words"] if a+w["start"]<clip["end"]]
                    cached={"rows":[r for r in rows if r["start"]<r["end"]],
                            **details,"coverage":[a,clip["end"]]}
                    out["performed"].append("speech")
                else:
                    out["reused"].append("speech_from_full_transcript")
                d["speech"]={**cached,"key":speech_key}
            except Exception as e:
                out["warnings"].append("Speech recognition unavailable: "+str(e))
        if d.get("speech",{}).get("key")==speech_key:
            out["speech"]=d["speech"]["rows"]
            out["speech_method"]=d["speech"].get("method")
    if do_speech:
        recognize_speech()
    # Classify non-speech audio when it is relevant, not for every spoken clip.
    speech_seconds=sum(r["end"]-r["start"] for r in (vad or {}).get("rows",[]))
    nonspeech=max(0.,clip["end"]-a-speech_seconds)
    full_sound=focus in ("sound","audio") or (focus=="auto" and vad is not None and
                          nonspeech>=min(2.,(clip["end"]-a)*.45))
    # An impulse may occur during speech. Don't let the speech-coverage gate
    # suppress every such candidate. Retain all measurements, but classify a
    # bounded set of the strongest transient contexts on the first pass.
    transients=[e for e in precision["events"] if "impulse_candidate" in e["reasons"]]
    do_sound=audible and (full_sound or focus=="auto" and bool(transients))
    sound_policy="full-v2" if full_sound else "transients-v2"
    if do_sound:
        if "sound" not in d or d.get("sound_policy") not in (sound_policy,"full-v2"):
            try:
                if "model" not in tagger_holder:
                    tagger_holder["model"]=sw.audio_tagger()
                tagger=tagger_holder["model"]
                if tagger is None:
                    raise vr.VideoError("No local sound classifier configured.")
                rows=[]
                requests=[]
                if full_sound:
                    t=a
                    while t<clip["end"]-1e-7:
                        q=min(t+5,clip["end"])
                        requests.append((t,q))
                        t=q
                # Extra classifier views around measured transitions. Their
                # context remains bounded by the user's audio interval.
                ranked=sorted(precision["events"] if full_sound else transients,
                              key=lambda e:-e["score"])[:3]
                requests.extend((e["start"],e["end"]) for e in ranked)
                contexts=set()
                for lo,hi in requests:
                    center=(lo+hi)/2
                    key=round(max(a,min(center-2.5,clip["end"]-5)),3)
                    if key in contexts:
                        continue
                    contexts.add(key)
                    events=sw.audio_events(tagger,waveform(),a,clip["end"],lo,hi)
                    if events and events not in rows:
                        rows.append(events)
                d["sound"]=rows
                d["sound_policy"]=sound_policy
                out["performed"].append("sound")
            except Exception as e:
                out["warnings"].append("Sound classification unavailable: "+str(e))
        else:
            out["reused"].append("sound")
        if "sound" in d:
            out["sound"]=d["sound"]
            # VAD is an inexpensive gate, not a final absence judgement.
            # If the second acoustic detector suggests speech, try ASR.
            if need_speech and not do_speech and any(
                c.get("score",0)>=.45 and any(word in c.get("label","").lower()
                for word in ("speech","conversation","narration","talking"))
                for event in d["sound"] for c in event.get("candidates",[])):
                recognize_speech()
    if focus=="speakers" and audible:
        if "speakers" not in d:
            try:
                d["speakers"]=_window_speakers(waveform(),a,clip["end"])
                out["performed"].append("speaker_diarization")
            except Exception as e:
                out["warnings"].append("Speaker separation unavailable: "+str(e))
        else:
            out["reused"].append("speaker_diarization")
        if "speakers" in d:
            from speaker_continuity import enrich,public
            _,emb=me.sherpa_paths()
            if emb.is_file() and not d["speakers"].get("continuity"):
                try:
                    d["speakers"],_=enrich(directory,folder,d["speakers"],waveform(),a,
                                           clip["end"],clip["audio_timing"],emb)
                except Exception as exc:
                    out["warnings"].append("Speaker continuity unavailable: "+str(exc))
            out["speaker_activity"]=d["speakers"]["rows"]
            out["speaker_diagnostics"]=d["speakers"]["info"]
            if out["speaker_diagnostics"].get("native_failure"):
                out["warnings"].append("Native diarization failed; fallback cannot resolve overlapping speakers.")
            out["speaker_continuity"]=public(d["speakers"])["continuity"]
            if "speech" in out:
                out["speech"]=me.align_segments(out["speech"],out["speaker_activity"])
                d["speakers"]["aligned_speech"]=out["speech"]
            out["speaker_scope"]="Local labels are preserved. Source speaker IDs are anonymous within-recording embedding hypotheses; unresolved speakers stay local."
    out["manifest"]=_save_audio_manifest(folder,d)
    return out


def _compact_preview(result):
    # The complete candidate list and native scan trace remain in the cache,
    # independently of the small context budget for the first response.
    out=dict(result)
    events=result.get("change_events",[])
    shown=sorted(events,key=lambda e:-e["score"])[:12]
    out["change_events"]=sorted(shown,key=lambda e:e["start"])
    out["change_events_omitted"]=len(events)-len(shown)
    return out


def _visual_observe(src,a,b,focus,roi,root,cookiefile):
    from PIL import Image
    import frame_decode as decoder
    from contextlib import closing
    from visual_evidence import crop_bounds
    import motion_evidence as visual
    from continuous_observation import scan_video
    # The native change scan is identical across these goals. Reuse old
    # per-focus caches as well as the common visual cache.
    src,local,directory,folder=visual._entry(src,root,cookiefile,
                                    ["adaptive-continuous-v3",a,b,"visual",roi])
    for cached_focus in dict.fromkeys((focus,"visual","auto","motion","text")):
        key=_key(["visual-v1","adaptive-continuous-v3",a,b,cached_focus,roi])
        hit=visual._cached(directory/"visual"/key)
        if hit is not None and not hit.get("warnings"):
            return _visual_focus(hit,src,focus,roi,root,cookiefile)
    media=visual._media(src,local,directory,cookiefile)
    scan=scan_video(media,a,b,roi)
    chosen={r["presentation_time"]:r for r in scan["chosen"]}
    selected=[]
    with closing(decoder.iter_exact(media,chosen)) as seq:
        for i,(frame,info) in enumerate(seq):
            spec=chosen[info["presentation_time"]]
            image,_=decoder.frame_image(frame)
            w,h=image.size
            bounds=crop_bounds(roi,w,h)
            image=image.crop(bounds)
            native=list(image.size)
            detail=focus=="text" or roi is not None or spec["detail"]
            edge=1920 if detail else 720
            image.thumbnail((edge,edge),Image.Resampling.LANCZOS)
            path=folder/f"sample-{i:04d}.jpg"
            visual._save(image,path)
            selected.append({**info,"time":info["actual_time"],"requested_time":info["actual_time"],
                             "path":str(path),"width":image.width,"height":image.height,
                             "source_display_size":[w,h],"source_crop_pixels":list(bounds),
                             "native_crop_size":native,"output_size":list(image.size),
                             "high_detail":detail})
    trace_path=folder/"scan-trace.json"
    vr.write_json(trace_path,{"columns":scan["trace_columns"],"rows":scan["trace"],"scan":scan["scan"]})
    result={"source":src,"kind":"preview","start":a,"end":b,"frames":selected,"roi":roi,
            "sampled_times":[r["actual_time"] for r in selected],
            "observation_mode":"continuous_change_scan",
            "scan":scan["scan"],"scan_trace":str(trace_path),
            "precision":{"native_frames_scanned":scan["scan"]["decoded_frames"],
                         "retained_frames":len(selected),"probe_resolution":scan["scan"]["probe_resolution"],
                         "detail_frames":sum(r["high_detail"] for r in selected)},
            "change_event_count":len(scan["events"]),"change_events":scan["events"],
            "preview_event_ids":scan["preview_event_ids"],
            "note":"Every decoded frame was probed at reduced resolution. Candidate changes and exact times are indexed even if no preview is retained. Change detection is not semantic recognition."}
    if not scan["scan"]["complete"]:
        result["warnings"]=["Native frame scan may be incomplete; inspect scan coverage."]
    if selected:
        from sensory_window import contact_sheet
        result["preview"]=contact_sheet(selected,folder/"preview.jpg")
    return _visual_focus(visual._finish(folder,result),src,focus,roi,root,cookiefile)


def _visual_focus(result,src,focus,roi,root,cookiefile):
    """Add only the specialist evidence needed by the caller."""
    out=_compact_preview(result)
    if focus!="text":
        out.pop("ocr",None)
        out.pop("ocr_scope",None)
        return out
    if result.get("ocr") is not None:
        return out
    from PIL import Image
    from contextlib import closing
    import frame_decode as decoder
    import motion_evidence as visual
    import visual_evidence as ve
    frames=result["frames"]
    # Preserve the exact selected PTS, but upgrade just the low-resolution
    # previews before OCR. Do not rerun the native frame scan.
    need={f["presentation_time"]:f for f in frames if not f.get("high_detail")}
    try:
        if need:
            src,local,directory,folder=visual._entry(src,root,cookiefile,
                ["adaptive-detail-v1",result["start"],result["end"],roi,list(need)])
            hit=visual._cached(folder)
            if hit is None:
                media=visual._media(src,local,directory,cookiefile)
                upgraded=[]
                with closing(decoder.iter_exact(media,need)) as seq:
                    for i,(frame,info) in enumerate(seq):
                        image,_=decoder.frame_image(frame)
                        w,h=image.size
                        bounds=ve.crop_bounds(roi,w,h)
                        image=image.crop(bounds)
                        native=list(image.size)
                        image.thumbnail((1920,1920),Image.Resampling.LANCZOS)
                        path=folder/f"sample-{i:04d}.jpg"
                        visual._save(image,path)
                        upgraded.append({**need[info["presentation_time"]],**info,
                            "path":str(path),"width":image.width,"height":image.height,
                            "source_display_size":[w,h],"source_crop_pixels":list(bounds),
                            "native_crop_size":native,"output_size":list(image.size),
                            "high_detail":True})
                if len(upgraded)!=len(need):
                    raise vr.VideoError("Some selected frames could not be recovered at their original timestamps.")
                hit=visual._finish(folder,{"source":src,"kind":"crop" if roi is not None else "native_frames",
                    "start":result["start"],"end":result["end"],"roi":roi,"frames":upgraded,
                    "note":"High-detail recovery of selected frames, not a continuous scan."})
            by_time={f["presentation_time"]:f for f in hit["frames"]}
            frames=[by_time.get(f["presentation_time"],f) for f in frames]
            out["detail_manifest"]=hit["manifest"]
        ocr=ve.read_ocr_frames(src,frames,root,roi)
        out["frames"]=frames
        out["precision"]={**result["precision"],"detail_frames":sum(f["high_detail"] for f in frames)}
        out["ocr"]=ocr["frames"]
        out["ocr_scope"]="selected_frames"
        out["ocr_manifests"]=ocr["manifests"]
    except Exception as exc:
        out.setdefault("warnings",[]).append("OCR unavailable: "+str(exc))
    return out


def observe(source,start=None,end=None,focus="auto",roi=None,language=None,cache_dir=None,cookiefile=None,
            query=None,anchor=None,reference=None):
    if focus not in FOCUSES:
        raise vr.VideoError("Unknown observation focus.")
    if focus!="separate" and (query is not None or anchor is not None or reference is not None or roi is not None and focus in ("audio","sound")):
        if roi is not None:
            from visual_evidence import crop_bounds
            crop_bounds(roi,100,100)
        from goal_observation import observe as observe_goal
        return observe_goal(source,start,end,focus,roi,language,vr.cache_root(cache_dir),
                            cookiefile,query,anchor,reference)
    if roi is not None and focus!="separate":
        from visual_evidence import crop_bounds
        crop_bounds(roi,100,100)
        if focus=="auto":
            focus="visual"
        elif focus not in ("visual","text","motion","sequence","objects"):
            raise vr.VideoError("A region is a visual observation scope.")
    root=vr.cache_root(cache_dir)
    from voice_detail import stem_context,observe_stem,observe_mix
    stem=stem_context(source,root)
    if stem is not None:
        if roi is not None:
            raise vr.VideoError("A selected audio stem has no visual region.")
        return observe_stem(stem,start,end,focus,language)
    src,local,directory=vr.source_cache(source,root)
    meta=_metadata(src,local,directory,cookiefile,focus)
    a,b=_scope(meta,start,end)
    requested_end=b
    if focus=="separate" and (start is None or end is None or not 0<b-a<=12):
        raise vr.VideoError("Prompted audio separation needs an explicit interval of at most 12 seconds.")
    page_size=12 if focus in ("overlap","sequence","objects","separate") else 30 if focus in SOURCE_FOCUSES or focus=="prosody" else 60 if focus=="motion" else 120
    b=min(b,a+page_size)
    out={"source":src,"title":meta.get("title"),"duration":meta.get("duration"),
         "focus":focus,"start":a,"end":b,"requested_end":requested_end,
         "warnings":[],"performed":[]}
    if b<requested_end:
        out["next_start"]=b
    if focus=="prosody":
        if a==b:
            raise vr.VideoError("Voice detail requires a nonempty audio interval.")
        if meta.get("has_audio") is False:
            out["warnings"].append("No audio stream.")
            return out
        try:
            detail=observe_mix(src,local,directory,a,b,language,cookiefile)
            out.update(voice_detail=detail)
            out["performed"].append("voice_detail")
            out["warnings"].extend(detail.get("warnings",[]))
        except Exception as exc:
            out["warnings"].append("Voice detail unavailable: "+str(exc))
        return out
    if focus in SOURCE_FOCUSES:
        if a==b:
            raise vr.VideoError("Source separation requires a nonempty audio interval.")
        if meta.get("has_audio") is False:
            out["warnings"].append("No audio stream.")
            return out
        try:
            from audio_sources import separate_window
            result=separate_window(src,a,b,focus,root,cookiefile,
                                   query=query,roi=roi,anchor=anchor,reference=reference)
            out["audio_sources"]=result
            out["warnings"].extend(result.get("warnings",[]))
            if result.get("status")=="estimated":
                out["performed"].append("audio_source_separation")
        except Exception as exc:
            out["warnings"].append(f"Audio source separation unavailable: {exc}")
            try:
                _,_,info=_clip(src,local,directory,a,b,cookiefile)
                out["audio_sources"]={**info,"status":"failed","stems":[]}
            except Exception as clip_error:
                out["warnings"].append(f"Original audio unavailable: {clip_error}")
        vr.cache.touch_result(out)
        return out
    if focus in VISUAL:
        if meta.get("has_video") is False:
            out["warnings"].append("No video stream.")
        else:
            try:
                if focus=="objects":
                    from object_observation import observe_objects
                    out["visual"]=observe_objects(src,a,b,roi,root,cookiefile)
                    out["performed"].append("automatic_object_observation")
                    out["warnings"].extend(out["visual"].get("warnings",[]))
                    if out["visual"].get("next_start") is not None:
                        out["end"]=out["visual"]["end"]
                        out["next_start"]=out["visual"]["next_start"]
                elif focus=="sequence":
                    from temporal_evidence import observe_sequence
                    out["visual"]=observe_sequence(src,a,b,roi,root,cookiefile)
                    out["performed"].append("ordered_visual_sequence")
                    out["warnings"].extend(out["visual"].get("warnings",[]))
                elif focus=="motion":
                    if b<=a:
                        raise vr.VideoError("Motion requires a time interval.")
                    # Native change scan locates transient changes; optical flow
                    # is then reserved for the intervals with observed changes.
                    from motion_evidence import scan_motion
                    out["visual"]=_visual_observe(src,a,b,focus,roi,root,cookiefile)
                    out["performed"].append("visual_samples")
                    out["warnings"].extend(out["visual"].get("warnings",[]))
                    candidates=sorted(out["visual"].get("change_events",[]),
                                      key=lambda e:-e["score"])[:3]
                    intervals=[]
                    for e in candidates:
                        lo=max(a,e["start"]-.1)
                        hi=min(b,e["end"]+.1)
                        if hi-lo<.1:
                            continue
                        if any(lo<old[1] and hi>old[0] for old in intervals):
                            continue
                        intervals.append((lo,hi))
                    if b-a<=2:
                        intervals=[(a,b)]
                    elif not intervals:
                        intervals=[(a,min(b,a+1))]
                    windows=[]
                    for lo,hi in sorted(intervals):
                        try:
                            windows.append(scan_motion(src,lo,hi,max(.025,min(.1,(hi-lo)/20)),
                                                       root,cookiefile=cookiefile,roi=roi))
                        except Exception as exc:
                            out["warnings"].append(f"Motion detail {lo:g}–{hi:g}s unavailable: {exc}")
                    out["motion"]={"kind":"motion","windows":windows,
                                   "coverage":"selected_change_intervals",
                                   "preview":next((w.get("preview") for w in windows if w.get("preview")),None),
                                   "note":"Dense optical flow is selective. All native-frame change candidates remain in the visual scan."}
                    if windows:
                        out["performed"].append("motion")
                else:
                    out["visual"]=_visual_observe(src,a,b,focus,roi,root,cookiefile)
                    out["performed"].append("visual_samples")
                    out["warnings"].extend(out["visual"].get("warnings",[]))
                    if "ocr" in out["visual"]:
                        out["performed"].append("ocr")
            except Exception as e:
                out["warnings"].append("Visual observation unavailable: "+str(e))
    if focus in AUDIO:
        if meta.get("has_audio") is False:
            out["warnings"].append("No audio stream.")
        elif a==b:
            out["warnings"].append("A point has no audio duration; use the timeline for overlapping existing evidence or supply an interval.")
        else:
            windows,next_start=_windows(a,b,focus)
            holder={}
            out["audio_windows"]=[]
            for lo,hi in windows:
                try:
                    out["audio_windows"].append(_audio_observe(src,local,directory,lo,hi,focus,language,cookiefile,holder))
                except Exception as e:
                    out["warnings"].append(f"Audio {lo:g}–{hi:g}s unavailable: {e}")
            if next_start is not None:
                out["next_start"]=next_start
            complete=len(out["audio_windows"])==len(windows) and all(
                w["end"]>=hi-.02 for w,(_,hi) in zip(out["audio_windows"],windows))
            out["audio_coverage"]="continuous_window_scan" if complete else "partial_window_scan"
            if any(not w.get("audio_timing",{}).get("complete",False) for w in out["audio_windows"]):
                out["audio_coverage"]="timestamp_gaps_or_partial"
    if focus=="auto" and a<b:
        from audio_clock import describe_source
        out["audio_video_clock"]=describe_source(src,local,directory)
    out["evidence_access"]={"frames":"Read individual returned image paths; crop at native resolution or sample more densely when needed."}
    if focus in AUDIO and a<b:
        out["evidence_access"]["audio"]="Use raw_audio for channel waveforms and spectrograms; listen_clip returns the decoded audio to audio-capable clients."
    out["warnings"].extend(w for window in out.get("audio_windows",[]) for w in window.get("warnings",[]))
    out["note"]="Focus and time restrict analysis, not necessarily transport: some sites require the full track download. No semantic summary is generated."
    vr.cache.touch_result(out)
    return out


def raw_audio(source,start,end,cache_dir=None,cookiefile=None):
    """No VAD, ASR, sound classifier or pitch model: per-channel PCM evidence."""
    import numpy as np
    from scipy.signal import stft
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=vr.cache_root(cache_dir)
    src,local,directory=vr.source_cache(source,root)
    meta=_metadata(src,local,directory,cookiefile,"audio")
    a,b=_scope(meta,start,end)
    if not 0<b-a<=30:
        raise vr.VideoError("Raw audio requires a nonempty interval of at most 30 seconds.")
    folder,path,info=_clip(src,local,directory,a,b,cookiefile)
    with wave.open(str(path),"rb") as f:
        if f.getsampwidth()!=2:
            raise vr.VideoError("Expected 16-bit PCM from the decoder.")
        pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").reshape(-1,f.getnchannels()).astype(np.float32)/32768
    rate=info["sample_rate"]
    channels=info["channels"]
    count=min(channels,4)
    measurements=[]
    for i in range(channels):
        y=pcm[:,i]
        measurements.append({"channel":i+1,"rms_dbfs":round(20*np.log10(max(float(np.sqrt(np.mean(y*y))),1e-8)),3),
                             "peak_dbfs":round(20*np.log10(max(float(np.max(np.abs(y))),1e-8)),3)})
    plot=folder/"raw-audio.png"
    if not plot.is_file():
        fig,axes=plt.subplots(count*2,1,figsize=(12,3*count),squeeze=False)
        for i in range(count):
            y=pcm[:,i]
            hop=max(1,math.ceil(len(y)/5000))
            n=len(y)//hop
            ax=axes[2*i,0]
            if n:
                block=y[:n*hop].reshape(n,hop)
                t=a+np.arange(n)*hop/rate
                ax.fill_between(t,block.min(1),block.max(1),linewidth=0)
            ax.set_xlim(a,info["end"])
            ax.set_ylim(-1,1)
            ax.set_ylabel(f"Ch {i+1}")
            ax.set_xlabel("Source time (s)")
            nperseg=min(2048,len(y))
            if nperseg>=8:
                freq,t,z=stft(y,fs=rate,nperseg=nperseg,noverlap=nperseg*3//4,boundary=None,padded=False)
                db=20*np.log10(np.maximum(np.abs(z),1e-8))
                ax=axes[2*i+1,0]
                ax.pcolormesh(a+t,freq,db,shading="auto",vmin=-95,vmax=0)
                ax.set_ylim(0,rate/2)
                ax.set_xlim(a,info["end"])
                ax.set_ylabel("Hz")
                ax.set_xlabel("Source time (s)")
        fig.tight_layout()
        tmp=folder/"raw-audio.tmp.png"
        fig.savefig(tmp,dpi=120)
        plt.close(fig)
        tmp.replace(plot)
    result={"source":src,**info,"channel_measurements":measurements,
            "plotted_channels":count,"acoustic_plot":str(plot),
            "note":"Waveform and linear-frequency STFT from source-channel PCM. No recognition model. PCM is decoded and quantized to 16 bits; original compressed track is retained separately."}
    vr.cache.touch_result(result)
    return result
