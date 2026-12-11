"""Goal-directed observation over the existing evidence engines.

The calling agent resolves references in conversation. The dispatcher accepts
a real evidence ID, object ID or visual region, not an invented description
of causal identity. All additional media work is bounded by the request.
"""
from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
import re

import cache_policy as cache
import video_reader as vr

QUERY_KIND={"sound":"sound","speech":"speech","visual":"frame","text":"ocr",
            "sequence":"clip","motion":"clip","objects":"object"}
AUDIO_FOCUS={"audio","speech","sound","speakers","prosody","vocals","background","overlap"}
VISUAL_FOCUS={"visual","text","motion","sequence","objects"}
ID_PATTERN=re.compile(r"(?:[0-9a-f]{32}|[0-9a-f]{12}:\d{4,}|voice:[0-9a-f]{16})")


def _merge(ranges):
    out=[]
    for a,b in sorted(ranges):
        if b<=a:
            continue
        if out and a<=out[-1][1]+1e-6:
            out[-1][1]=max(b,out[-1][1])
        else:
            out.append([a,b])
    return out


def _missing(a,b,ranges):
    out=[]
    for lo,hi in _merge((max(a,x),min(b,y)) for x,y in ranges):
        if lo>a+1e-6:
            out.append([a,lo])
        a=max(a,hi)
    if b>a+1e-6:
        out.append([a,b])
    return out


def _chunks(a,b,size):
    while a<b-1e-7:
        hi=min(b,a+size)
        yield a,hi
        a=hi


def _index(directory):
    import timeline_index as ti
    path=directory/ti.DB_NAME
    if path.exists() and not cache._safe_chain(directory,path):
        raise vr.VideoError("Unsafe timeline database path.")
    db,_=ti._connect(path)
    try:
        ti.refresh(directory,db)
        return db
    except Exception:
        db.close()
        raise


def _raw_ranges(src,local,directory):
    from audio_semantics import _assets
    with closing(_index(directory)) as db:
        assets=_assets(db,src,local,directory)
        return _merge((float(a),float(b)) for x in assets
                      for a,b in x["timing"].get("observed_ranges",[]))


def _prepare_audio(src,local,directory,a,b,cookiefile):
    from adaptive_observation import _clip
    existing=_raw_ranges(src,local,directory)
    work=[]
    for lo,hi in _missing(a,b,existing):
        for x,y in _chunks(lo,hi,30):
            _,path,info=_clip(src,local,directory,x,y,cookiefile)
            work.append({"start":x,"end":y,"audio_clip":str(path),
                         "observed_ranges":info["audio_timing"]["observed_ranges"]})
    return {"reused_ranges":_merge((max(a,x),min(b,y)) for x,y in existing),
            "decoded_windows":work,
            "unobserved_ranges":_missing(a,b,_raw_ranges(src,local,directory))}


def _prepare_reference(src,local,directory,a,b,cookiefile):
    """A reference can straddle adjacent cached windows; require one valid span."""
    from audio_semantics import _assets,_select
    from adaptive_observation import _clip
    with closing(_index(directory)) as db:
        asset=_select(_assets(db,src,local,directory),a,b)
    if asset is not None:
        return {"start":a,"end":b,"reused":True}
    _,path,info=_clip(src,local,directory,a,b,cookiefile)
    return {"start":a,"end":info["end"],"reused":False,
            "audio_clip":str(path),"complete":info["audio_timing"]["complete"]}


def _coverage(directory,kind,a,b):
    with closing(_index(directory)) as db:
        # Continuous coverage of the relevant operation, not just one
        # sampled point or a proposed clip.
        if kind=="speech":
            modes=("transcribed_window",)
        elif kind=="clip" or kind=="frame":
            modes=("native_low_resolution_scan",)
            kind="frame"
        else:
            return []
        q="SELECT start,end FROM coverage WHERE kind=? AND mode IN ("+",".join("?" for _ in modes)+") AND end>=? AND start<=?"
        return _merge((max(a,r[0]),min(b,r[1])) for r in db.execute(q,[kind,*modes,a,b]))


def _row(row,directory):
    data=json.loads(row["data"])
    if data.get("asset"):
        p=directory/data["asset"]
        data["asset"]=str(p) if cache._safe_chain(directory,p) else None
        if data["asset"]:
            cache.touch(p)
    return {"id":row["identity"],"kind":row["kind"],"start":row["start"],"end":row["end"],
            "text":row["text"],"artifact":row["artifact"],**data}


def _resolve(directory,anchor):
    """Resolve a literal source-local ID; never infer what 'that thing' means."""
    if not isinstance(anchor,str) or not ID_PATTERN.fullmatch(anchor):
        raise vr.VideoError("Use an actual returned evidence/object ID as anchor, or a visual ROI.")
    with closing(_index(directory)) as db:
        if re.fullmatch(r"[0-9a-f]{32}",anchor):
            rows=[_row(r,directory) for r in db.execute("SELECT * FROM observation WHERE identity=? ORDER BY id",(anchor,))]
        elif anchor.startswith("voice:"):
            rows=[_row(r,directory) for r in db.execute("SELECT * FROM observation WHERE kind='speaker' AND json_extract(data,'$.source_speaker_id')=? ORDER BY start,end",(anchor,))]
        else:
            rows=[_row(r,directory) for r in db.execute("SELECT * FROM observation WHERE kind IN ('object','track') AND json_extract(data,'$.object_id')=? ORDER BY start,end",(anchor,))]
        if not rows:
            raise vr.VideoError("Anchor is not present in the retained evidence for this source.")
        first=rows[0]
        obj=first.get("object_id")
        if obj:
            tracks=[_row(r,directory) for r in db.execute("SELECT * FROM observation WHERE kind='track' AND json_extract(data,'$.object_id')=? ORDER BY start,end",(obj,))]
            # Conflicting samples from overlapping runs are kept separate.
            # Choose one artifact per time; disagreement marks the sample.
            samples={}
            for r in tracks:
                t=r["start"]
                old=samples.get(t)
                if old is None:
                    samples[t]=r
                elif old.get("roi")!=r.get("roi"):
                    samples[t]={**old,"needs_reconfirmation":True}
            return {"id":obj,"kind":"object","samples":list(samples.values()),
                    "observations":rows,"artifacts":sorted({r["artifact"] for r in tracks})}
        if first["kind"]=="track":
            tracks=[_row(r,directory) for r in db.execute("SELECT * FROM observation WHERE kind='track' AND artifact=? ORDER BY start",(first["artifact"],))]
            return {"id":anchor,"kind":"object","samples":tracks,
                    "observations":rows[:8],"artifacts":[first["artifact"]]}
        return {"id":anchor,"kind":first["kind"],"samples":[],
                "observations":rows,"artifacts":sorted({r["artifact"] for r in rows})}


def _display_roi(row):
    roi=row.get("roi")
    if not roi or row.get("needs_reconfirmation"):
        return None
    if row.get("status") in ("lost","searching","stopped","uncertain"):
        return None
    if row.get("coordinate_space")=="selected_region":
        outer=row.get("observation_roi")
        if not outer:
            return None
        x,y,w,h=roi
        ox,oy,ow,oh=outer
        roi=[ox+x*ow,oy+y*oh,w*ow,h*oh]
    return roi


def _target_changes(src,local,directory,samples,a,b,cookiefile):
    """Measure change in the followed region, not whole-screen motion.

    Pair sampled target positions with actual nearby decoded frames. Crop
    appearance is a cue even for an object whose bounding box stays still.
    """
    import cv2
    import numpy as np
    import frame_decode as decoder
    from visual_evidence import crop_bounds
    points=[]
    for r in samples:
        t=float(r["start"])
        roi=_display_roi(r)
        if roi and a<=t<=b:
            points.append((t,roi,r))
    points=sorted(points,key=lambda p:p[0])
    if not points:
        return [],[],[]
    # Quantize request times downward and verify that returned PTS really
    # corresponds to the saved track sample. Never silently use a later frame.
    targets={}
    for t,roi,r in points:
        targets.setdefault(max(0,math.floor(t*1000+1e-6)),[]).append((t,roi,r))
    media=vr.acquire_media(src,local,directory,"video",cookiefile)
    crops=[]
    with closing(decoder.iter_pyav(media,sorted(targets),allow_partial=True)) as seq:
        for ms,frame,info in seq:
            for t,roi,r in targets[ms]:
                if abs(info["actual_time"]-t)>.002 or not a<=info["actual_time"]<=b:
                    continue
                image,_=decoder.frame_image(frame)
                crop=image.crop(crop_bounds(roi,*image.size))
                if min(crop.size)<4:
                    continue
                arr=cv2.resize(np.asarray(crop.convert("RGB")),(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)/255
                crops.append((float(info["actual_time"]),roi,arr,r))
    changes=[]
    for (t0,r0,img0,row0),(t1,r1,img1,row1) in zip(crops,crops[1:]):
        if not 0<t1-t0<=.75 or row1.get("status") in ("reidentified","reappeared_candidate","initialized","corrected") and row0.get("artifact")!=row1.get("artifact"):
            continue
        x,y,w,h=r0
        x1,y1,w1,h1=r1
        motion=math.hypot(x1+w1/2-x-w/2,y1+h1/2-y-h/2)
        area=abs(math.log(max(w1*h1,1e-8)/max(w*h,1e-8)))
        appearance=float(np.abs(img1-img0).mean())
        changes.append({"start":t0,"end":t1,"center_displacement_fraction":round(motion,6),
                        "log_area_change":round(area,6),"crop_rgb_change":round(appearance,6),
                        "score":round(max(motion/.02,area/.25,appearance/.09),5),
                        "roi_before":r0,"roi_after":r1})
    return changes,[{"time":t,"roi":roi} for t,roi,_,_ in crops],_merge((r["start"],r["end"]) for r in changes)


def _select_events(changes):
    """Choose distinct activity cues, retaining all measurements in output."""
    selected=[]
    for r in sorted(changes,key=lambda x:-x["score"]):
        if r["score"]<1 or any(r["start"]<x["end"]+.15 and r["end"]>x["start"]-.15 for x in selected):
            continue
        selected.append(r)
        if len(selected)>=6:
            break
    return sorted(selected,key=lambda r:r["start"])


def _target_audio(src,local,directory,a,b,anchor,roi,query,root,cookiefile):
    from adaptive_observation import _clip
    from continuous_observation import audio_probe
    from motion_evidence import track_region
    import timeline_index as ti
    warnings=[]
    if anchor and anchor["samples"]:
        samples=anchor["samples"]
        # Use an explicitly resolved trajectory; if outside it, do not
        # assume the identity continues or that the object is absent.
        track_ref={"id":anchor["id"],"artifacts":anchor["artifacts"]}
    elif roi is not None:
        d=track_region(src,a,b,roi,step=.10,cache_dir=root,cookiefile=cookiefile,max_edge=640)
        samples=[{**r,"start":r["time"],"artifact":d["manifest"]} for r in d["trajectory"]]
        track_ref={"manifest":d["manifest"],"preview":d.get("preview")}
    elif anchor and anchor["kind"] in ("frame","crop","object","track","motion"):
        # A frame or object observation may contain a starting region.
        first=next((r for r in anchor["observations"] if _display_roi(r) and a<=r["start"]<b),None)
        if first is None:
            return {"status":"target_reference_needed","anchor":anchor["id"],
                    "warnings":["The selected evidence does not provide a usable object region in this interval. Locate the object or supply a region first."]}
        d=track_region(src,first["start"],b,_display_roi(first),step=.10,cache_dir=root,cookiefile=cookiefile,max_edge=640)
        samples=[{**r,"start":r["time"],"artifact":d["manifest"]} for r in d["trajectory"]]
        track_ref={"id":anchor["id"],"manifest":d["manifest"],"preview":d.get("preview")}
    else:
        raise vr.VideoError("A visual target or object trajectory is required for an object-guided audio observation.")
    changes,points,covered=_target_changes(src,local,directory,samples,a,b,cookiefile)
    result={"status":"target_observed" if points else "target_not_observed",
            "target":track_ref,"target_samples":points,"target_change_measurements":changes,
            "target_sampled_intervals":covered,"target_unobserved_intervals":_missing(a,b,covered),
            "audio_events":[],"paired_candidates":[],"controls":[],"warnings":warnings,
            "note":"Temporal and appearance associations only. A stationary object may emit sound; simultaneous events may have another source."}
    if not points:
        warnings.append("No usable target trajectory in this interval. Re-find or track the object here; lack of a track is not evidence of absence.")
        return result
    # A continuous cheap audio scan is appropriate for this bounded target
    # question, including stable periods and delayed/continuous sounds.
    folder,path,info=_clip(src,local,directory,a,b,cookiefile)
    timing=info["audio_timing"]
    result["audio_clip"]=str(path)
    result["audio_timing"]=timing
    result["audio_video_clock"]=__import__("audio_clock").describe_source(src,local,directory)
    if not timing["observed_native_samples"]:
        warnings.append("No decoded audio within the requested scope.")
        return result
    from audio_events import observe as observe_events
    try:
        event_data=observe_events(path,timing)
        result["acoustic_intervals"]={"count":len(event_data["events"]),
                "candidates":event_data["events"][:48],"manifest":str(folder/"sound-events.json"),
                "note":event_data["note"]}
    except Exception as exc:
        warnings.append("Acoustic interval localization unavailable: "+str(exc))
    # Keep the ordinary audio-window manifest so subsequent timeline
    # queries can reuse the same measurements.
    from adaptive_observation import _load_audio_manifest,_save_audio_manifest
    d=_load_audio_manifest(folder,a,b)
    d.update(info)
    if d.get("probe",{}).get("version")!=2:
        d["probe"]=audio_probe(path,a,info["end"])
    precision=d["probe"]["precision"]
    observed=timing["observed_ranges"]
    def observed_range(lo,hi):
        return any(x<=lo+1e-7 and y>=hi-1e-7 for x,y in observed)
    events=[e for e in precision["events"] if observed_range(e["start"],e["end"])]
    result["audio_event_count"]=len(events)
    result["audio_events"]=events[:64]
    result["audio_events_omitted"]=max(0,len(events)-64)
    result["audio_scan_manifest"]=_save_audio_manifest(folder,d)
    active=_select_events(changes)
    for change in active:
        candidates=[]
        for event in events:
            gap=max(0.,event["start"]-change["end"],change["start"]-event["end"])
            if gap<=.40:
                candidates.append({**event,"interval_gap_seconds":round(gap,6),
                                   "peak_minus_visual_midpoint_seconds":round(event["peak_time"]-(change["start"]+change["end"])/2,6)})
        candidates.sort(key=lambda e:(e["interval_gap_seconds"],-e["score"]))
        # Extract a real audio excerpt around the target change, even if
        # the waveform detector found no sharp transient.
        lo=max(a,change["start"]-.40)
        hi=min(b,change["end"]+.60)
        if hi-lo<.02:
            continue
        _,clip,clip_info=_clip(src,local,directory,lo,hi,cookiefile)
        result["paired_candidates"].append({"target_change":change,
                "audio_start":lo,"audio_end":clip_info["end"],"audio_clip":str(clip),
                "audio_timing_complete":clip_info["audio_timing"]["complete"],
                "nearby_audio_events":candidates[:4]})
    # Stable comparison windows help distinguish a persistent sound from
    # an onset correlated with a particular visual action.
    for r in sorted(changes,key=lambda x:x["score"]):
        if r["score"]>=.5:
            break
        lo=max(a,r["start"]-.30)
        hi=min(b,r["end"]+.30)
        if any(lo<x["end"]+.15 and hi>x["start"]-.15 for x in active):
            continue
        if any(lo<x["end"] and hi>x["start"] for x in result["controls"]):
            continue
        if hi-lo<.02:
            continue
        _,clip,ci=_clip(src,local,directory,lo,hi,cookiefile)
        result["controls"].append({"start":lo,"end":ci["end"],"audio_clip":str(clip),
                                   "target_change_score":r["score"],"audio_timing_complete":ci["audio_timing"]["complete"]})
        if len(result["controls"])>=3:
            break
    if not active:
        warnings.append("No strong sampled target change; inspect the complete audio and target samples for sustained sound or subtle motion.")
    if query:
        q=ti.lookup(src,a,b,query=query,kind="sound",limit=48,cache_dir=root)
        result["sound_search"]=q.get("semantic",{})
        warnings.extend(result["sound_search"].get("warnings",[]))
    return result


def observe(source,start,end,focus,roi,language,root,cookiefile,query,anchor,reference=None):
    """One bounded evidence-led step; the calling agent can continue it."""
    import adaptive_observation as ao
    import timeline_index as ti
    query=query.strip() if isinstance(query,str) else None
    if query and len(query)>200:
        raise vr.VideoError("Observation query must be at most 200 characters.")
    src,local,directory=vr.source_cache(source,root)
    target=_resolve(directory,anchor) if anchor is not None else None
    if reference is not None:
        if query or anchor is not None or roi is not None or focus not in ("sound","sequence","motion"):
            raise vr.VideoError("A similarity search uses a reference interval with sound, sequence or motion focus.")
        if not isinstance(reference,(list,tuple)) or len(reference)!=2:
            raise vr.VideoError("Reference must contain its start and end times.")
        r0,r1=map(ti._numeric,reference)
        maximum=10 if focus=="sound" else 12
        if r0 is None or r1 is None or not 0<=r0<r1<=7*86400 or r1-r0>maximum:
            raise vr.VideoError(f"Reference interval must be nonempty and at most {maximum} seconds.")
        reference=[r0,r1]
    # The reasoning agent chooses the operation. An anchor determines
    # where to look, not which modality must be inspected next.
    if focus=="auto" and query:
        raise vr.VideoError("Choose the observation focus that can answer the query.")
    if query and focus not in QUERY_KIND:
        raise vr.VideoError("Use a search-compatible focus: "+", ".join(QUERY_KIND)+".")
    target_audio=focus in ("audio","sound") and (roi is not None or target and target["kind"]=="object")
    if roi is not None and not target_audio and query:
        raise vr.VideoError("Search the selected region with a focused visual observation first; do not mix full-frame query results into the ROI.")
    meta=ao._metadata(src,local,directory,cookiefile,"auto" if target_audio else focus)
    if reference is not None and meta.get("duration") is not None and reference[1]>float(meta["duration"])+1e-6:
        raise vr.VideoError("Reference interval is outside the source duration.")
    # An anchor supplies a sensible default scope when none was specified.
    if start is None and end is None and target:
        rows=target["samples"] or target["observations"]
        start=min(r["start"] for r in rows)
        end=max(r["end"] for r in rows)
        if end<=start:
            # A point is still a valid visual observation. Other modalities
            # need a small surrounding interval unless the caller supplies it.
            if focus in AUDIO_FOCUS or focus in ("sequence","motion","objects"):
                start=max(0.,start-.5)
                end=min(float(meta.get("duration") or 7*86400),end+.75)
    if (reference is not None or query) and start is not None and end is None:
        end=meta.get("duration")
        if end is None:
            raise vr.VideoError("Search duration is unknown; specify an end time.")
    elif start is not None and end is None and (target_audio or focus in AUDIO_FOCUS):
        end=min(float(meta.get("duration") or 7*86400),float(start)+3.)
    a,requested_end=ao._scope(meta,start,end)
    page_size=12 if target_audio or focus in ("objects","overlap") else 30
    b=min(requested_end,a+page_size)
    result={"source":src,"focus":focus,"start":a,"end":b,"requested_end":requested_end,
            "query":query,"anchor":anchor,"performed":[],"warnings":[]}
    if reference is not None:
        result["reference"]=reference
    if b<requested_end:
        # Overlap adjacent retrieval pages so sounds/actions crossing a
        # page boundary can also become candidates. Downstream results may
        # overlap and must not be counted as separate occurrences.
        overlap=10 if reference is not None or focus in ("sound","sequence","motion") and query else 0
        result["next_start"]=max(a+1,b-overlap)
    if target_audio:
        if b<=a:
            raise vr.VideoError("Object-guided sound observation requires an interval.")
        if meta.get("has_audio") is False or meta.get("has_video") is False:
            result["warnings"].append("Both audio and visual evidence are needed for this relation.")
            return result
        evidence=_target_audio(src,local,directory,a,b,target,roi,query,root,cookiefile)
        result["target_evidence"]=evidence
        result["performed"].append("target_guided_audio")
        result["warnings"].extend(evidence.get("warnings",[]))
        return result
    if target:
        # A reference is reusable across every existing backend. Explicit
        # time bounds may extend beyond the original evidence (before/after
        # context); the agent, not a hard-coded relation, controls that scope.
        result["anchor_evidence"]=target["observations"][:24]
        result["anchor_observation_count"]=len(target["observations"])
        result["performed"].append("resolve_evidence_anchor")
        if not query:
            d=ao.observe(src,a,b,focus,roi,language,root,cookiefile)
            result["related_windows"]=[d]
            result["warnings"].extend(d.get("warnings",[]))
            if d.get("next_start") is not None:
                result["next_start"]=d["next_start"]
                result["end"]=d["end"]
            return result
    if not query and reference is None:
        return ao.observe(src,a,b,focus,roi,language,root,cookiefile)
    kind=QUERY_KIND[focus]
    if focus=="sound":
        result["acquisition"]=_prepare_audio(src,local,directory,a,b,cookiefile)
        if result["acquisition"]["decoded_windows"]:
            result["performed"].append("missing_audio_decode")
        if reference is not None:
            result["reference_acquisition"]=_prepare_reference(src,local,directory,*reference,cookiefile)
    else:
        existing=_coverage(directory,kind,a,b)
        missing=_missing(a,b,existing)
        if a==b:
            missing=[(a,b)]
        result["acquisition"]={"reused_ranges":existing,"observations":[]}
        # Scene candidates are already generated by a native visual scan.
        # Do not run flow or segmentation merely to search action text.
        scan_focus="visual" if focus in ("sequence","motion") else focus
        for lo,hi in missing:
            d=ao.observe(src,lo,hi,scan_focus,roi,language,root,cookiefile)
            result["acquisition"]["observations"].append(d)
            result["warnings"].extend(d.get("warnings",[]))
            if focus=="objects" and d.get("next_start") is not None and d["next_start"]<hi:
                b=d["end"]
                result["end"]=b
                result["next_start"]=d["next_start"]
                break
        if missing:
            result["performed"].append("missing_"+scan_focus+"_observation")
    found=ti.lookup(src,a,b,query=query,kind=kind,limit=48,cache_dir=root,reference=reference)
    result["retrieval"]=found
    result["performed"].append("focused_retrieval")
    result["warnings"].extend(found.get("semantic",{}).get("warnings",[]))
    return result
