"""Ordered visual evidence and reference-clip retrieval.

Uses actual decoded presentation timestamps, never reconstructs a video from
shuffled preview frames. Model inference is lazy and optional; image/flow
sequence matching remains available without new weights.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path

import frame_decode as decoder
import video_reader as vr
import cache_policy as cache

FRAMES=8
SEARCH_PAGE=48
BASE=Path(__file__).resolve().parent/"models"
REQUIRED=("config.json","model.safetensors","preprocessor_config.json","tokenizer.json",
          "tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt")


def candidate_windows(manifest):
    """Multi-scale proposals over an observed native-frame span, including quiet periods."""
    scan=manifest.get("scan") or {}
    a=scan.get("first_frame")
    b=scan.get("last_frame_end") or scan.get("last_frame")
    if a is None or b is None or manifest.get("end") is None:
        return []
    a=max(float(a),float(manifest["start"]))
    b=min(float(b),float(manifest["end"]))
    if b-a<.1 or scan.get("decoded_frames",0)<2:
        return []
    found={}
    def add(lo,hi,reason):
        lo,hi=round(max(a,lo),6),round(min(b,hi),6)
        if hi-lo<.1:
            return
        key=(lo,hi)
        if key not in found:
            found[key]={"start":lo,"end":hi,"reason":reason}
    if b-a<=12:
        add(a,b,"whole_observation")
    for width in (1.,2.,4.,8.):
        if b-a<width:
            continue
        count=int(math.floor((b-a-width)/(width/2)+1e-6))
        for i in range(count+1):
            lo=a+i*width/2
            add(lo,lo+width,"overlapping_time_window")
        add(b-width,b,"overlapping_time_window")
    for event in manifest.get("change_events",[]):
        # Keep context on both sides of measured changes.
        add(float(event["start"])-.25,float(event["end"])+.25,"change_context")
    return sorted(found.values(),key=lambda x:(x["start"],x["end"]))


def cached_media(source,directory):
    """Resolve an already acquired video only. No download in a timeline query."""
    from audio_clock import existing_media
    path=existing_media(source,Path(source).is_file(),directory,"video")
    if path:
        cache.touch(path)
    return path


def _pixel_image(frame,roi,edge):
    from PIL import Image
    from visual_evidence import crop_bounds
    rotation=float(getattr(frame,"rotation",0) or 0)
    if roi is None and rotation%360==0:
        # Resize during conversion, not after materializing the full frame.
        scale=min(1.,edge/max(frame.width,frame.height))
        w,h=max(1,round(frame.width*scale)),max(1,round(frame.height*scale))
        return frame.reformat(width=w,height=h,format="rgb24",interpolation="AREA").to_image()
    image,_=decoder.frame_image(frame)
    if roi is not None:
        image=image.crop(crop_bounds(roi,*image.size))
    image.thumbnail((edge,edge),Image.Resampling.LANCZOS)
    return image


def sample_many(media,windows,count=FRAMES,edge=384):
    """Batch nearby time targets on one decoder; retain actual ordered frames.

    Low frame-rate clips can repeat an actual frame for the fixed-size model
    input. Missing targets are disclosed, never assigned fabricated PTS.
    """
    slots=[[] for _ in windows]
    lookup=defaultdict(list)
    for i,(a,b,roi) in enumerate(windows):
        slots[i]=[None]*count
        for j in range(count):
            t=a+(b-a)*(j+.5)/count
            ms=max(math.ceil(a*1000-1e-8),math.floor(t*1000))
            if ms/1000<b:
                lookup[ms].append((i,j))
    last_key=None
    images={}
    with closing(decoder.iter_pyav(media,sorted(lookup),allow_partial=True)) as seq:
        for ms,frame,info in seq:
            pts=(info["stream_index"],info["pts"],info["time_base"])
            if pts!=last_key:
                images={}
                last_key=pts
            for i,j in lookup[ms]:
                a,b,roi=windows[i]
                if not a<=info["actual_time"]<b:
                    continue
                key=tuple(roi) if roi is not None else None
                if key not in images:
                    images[key]=_pixel_image(frame,roi,edge)
                slots[i][j]=(images[key],dict(info))
    output=[]
    for row,(a,b,roi) in zip(slots,windows):
        valid=[i for i,v in enumerate(row) if v is not None]
        if not valid:
            # Very short/VFR interval may have no frame at the rounded target.
            with closing(decoder.iter_native(media,a,b)) as seq:
                first=next(seq,None)
            if first is None:
                output.append(None)
                continue
            f,info=first
            row[0]=(_pixel_image(f,roi,edge),dict(info))
            valid=[0]
        missing=count-len(valid)
        # Pad with nearest actual sampled image for a fixed-frame model.
        # Do not extrapolate motion into those slots.
        row=[v if v is not None else row[min(valid,key=lambda k:abs(k-i))]
             for i,v in enumerate(row)]
        output.append({"images":[x[0] for x in row],"frames":[x[1] for x in row],
                       "missing_targets":missing,
                       "distinct_frames":len({(x[1]["stream_index"],x[1]["pts"],x[1]["time_base"]) for x in row})})
    return output


def _flow(previous,current):
    import cv2
    import numpy as np
    a=cv2.cvtColor(previous,cv2.COLOR_RGB2GRAY)
    b=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY)
    f=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
    # Signed spatial means retain direction. Normalized image fractions
    # avoid interpreting pixels as world-space distances.
    blocks=cv2.resize(f,(4,4),interpolation=cv2.INTER_AREA)/96.
    magnitude=np.linalg.norm(f,axis=2)/96.
    return blocks,float(np.percentile(magnitude,90))


def features(images):
    """Ordered low-resolution appearance and signed motion, not action labels."""
    import cv2
    import numpy as np
    pixels=[cv2.resize(np.asarray(im.convert("RGB")),(96,96),interpolation=cv2.INTER_AREA)
            for im in images]
    appearance=np.stack([cv2.resize(im,(12,12),interpolation=cv2.INTER_AREA)
                         .astype(np.float32).reshape(-1)/255. for im in pixels])
    delta=np.diff(appearance,axis=0)
    flows=[]
    magnitudes=[]
    for a,b in zip(pixels,pixels[1:]):
        flow,mag=_flow(a,b)
        flows.append(flow)
        magnitudes.append(mag)
    return {"appearance":appearance,"delta":delta,
            "flow":np.asarray(flows,dtype=np.float32),
            "magnitude":magnitudes}


def _dtw_cost(cost,band=2):
    """Constrained dynamic time warping with monotone alignment."""
    import numpy as np
    n,m=cost.shape
    d=np.full((n+1,m+1),np.inf,dtype=np.float64)
    d[0,0]=0.
    for i in range(1,n+1):
        for j in range(max(1,i-band),min(m,i+band)+1):
            d[i,j]=cost[i-1,j-1]+min(d[i-1,j-1],d[i-1,j]+.025,d[i,j-1]+.025)
    return float(d[n,m]/max(n,m))


def distance(ref,other):
    import numpy as np
    from scipy.spatial.distance import cdist
    def cost(a,b,scale):
        a=a.reshape(len(a),-1)
        b=b.reshape(len(b),-1)
        return cdist(a,b,"cityblock")/max(1,a.shape[1])*scale
    appearance=_dtw_cost(cost(ref["appearance"],other["appearance"],1.))
    # Align changes independently so common static backgrounds cannot
    # dominate the whole comparison. Keep the signed direction.
    delta=_dtw_cost(cost(ref["delta"],other["delta"],4.))
    flow=_dtw_cost(cost(ref["flow"],other["flow"],8.))
    return appearance*.35+delta*.40+flow*.25


def _reverse(f):
    import numpy as np
    # Reverse the time ordering AND sign of differences/flow. Flow reversal
    # is an approximation on its original spatial grid.
    return {"appearance":f["appearance"][::-1],"delta":-f["delta"][::-1],
            "flow":-f["flow"][::-1],"magnitude":list(reversed(f["magnitude"]))}


def compare(ref,other):
    forward=distance(ref,other)
    reverse=distance(ref,_reverse(other))
    return {"distance":round(forward,6),"reverse_distance":round(reverse,6),
            "order_margin":round(reverse-forward,6)}


def model_path():
    configured=os.environ.get("VIDEO_READER_VIDEO_EMBEDDING_MODEL")
    local=BASE.parent/"video_reader.local.json"
    if not configured and local.is_file():
        try:
            configured=vr.load_json(local).get("video_embedding_model")
        except (OSError,ValueError):
            pass
    paths=[Path(configured).expanduser()] if configured else [BASE/"xclip-base-patch32"]
    return next((p.resolve() for p in paths if all((p/n).is_file() and (p/n).stat().st_size>0 for n in REQUIRED)),None)


def _encoder(path):
    import torch
    from model_runtime import POOL,file_identity,GIB
    identity=file_identity(*(path/n for n in REQUIRED))
    def load(device):
        from transformers import XCLIPModel,XCLIPProcessor
        processor=XCLIPProcessor.from_pretrained(str(path),local_files_only=True,use_fast=False)
        dtype=torch.float16 if device=="cuda" else torch.float32
        model=XCLIPModel.from_pretrained(str(path),local_files_only=True,use_safetensors=True,
                                         dtype=dtype).to(device).eval()
        return model,processor
    for device in ("cuda","cpu") if torch.cuda.is_available() else ("cpu",):
        try:
            model,processor=POOL.get("semantic-video",(identity,device),device,
                    lambda:load(device),estimated=sum(v[1] for v in identity)*2,workspace=GIB)
            key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
            return model,processor,device,key
        except Exception:
            if device=="cpu":
                raise
            POOL.discard("semantic-video","cuda")


def _content(sample):
    h=hashlib.sha256()
    for im in sample["images"]:
        h.update(str(im.size).encode())
        h.update(im.tobytes())
    return h.hexdigest()


def _semantic_scores(db,samples,query,path):
    """Use the official video-conditioned X-CLIP forward, not independent CLIP scores."""
    import torch
    import numpy as np
    model,processor,device,key=_encoder(path)
    query_hash=hashlib.sha256(query.encode()).hexdigest()
    hashes=[_content(s) for s in samples]
    scores={}
    for content in set(hashes):
        row=db.execute("SELECT score FROM clip_score WHERE model=? AND content=? AND query=?",
                       (key,content,query_hash)).fetchone()
        if row is not None:
            scores[content]=float(row[0])
    missing={}
    for h,sample in zip(hashes,samples):
        if h not in scores:
            missing.setdefault(h,sample)
    items=list(missing.items())
    for i in range(0,len(items),2):
        batch=items[i:i+2]
        # XCLIPProcessor's generic video routing in Transformers 5.3 can
        # silently omit pixel_values. Use its actual video image processor
        # and tokenizer directly, preserving [batch, frames, C, H, W].
        pixels=processor.image_processor([s["images"] for _,s in batch],return_tensors="pt")
        inputs={**pixels,**processor.tokenizer([query],padding=True,truncation=True,
                                                return_tensors="pt")}
        dtype=next(model.parameters()).dtype
        inputs={k:v.to(device=device,dtype=dtype) if v.is_floating_point() else v.to(device)
                for k,v in inputs.items()}
        with torch.inference_mode():
            output=model(**inputs)
            similarity=output.logits_per_video.float()/model.logit_scale.float().exp()
            values=similarity[:,0].cpu().numpy()
        if len(values)!=len(batch) or not np.isfinite(values).all():
            raise ValueError("Invalid video-text scores.")
        with db:
            db.executemany("INSERT OR REPLACE INTO clip_score(model,content,query,score) VALUES(?,?,?,?)",
                           [(key,h,query_hash,float(value)) for (h,_),value in zip(batch,values)])
        scores.update((h,float(v)) for (h,_),v in zip(batch,values))
    with db:
        db.execute("DELETE FROM clip_score WHERE rowid IN (SELECT rowid FROM clip_score ORDER BY rowid DESC LIMIT -1 OFFSET 12000)")
    return [scores[h] for h in hashes],len(missing)


def search(db,source,directory,start,end,query,reference,offset,limit):
    """Score a bounded page of candidate windows; never silently skip later pages."""
    import numpy as np
    from semantic_retrieval import _rows,_brief
    warnings=[]
    rows=[r for r in _rows(db,start,end,("clip",)) if r["start"]>=start and r["end"]<=end]
    # Exact duplicate spans from several observation manifests are grouped.
    unique={}
    for r in rows:
        data=json.loads(r["data"])
        k=(r["start"],r["end"],tuple(data.get("roi") or ()))
        unique.setdefault(k,r)
    rows=[r for r in unique.values() if reference is None or json.loads(r["data"]).get("roi") is None]
    page=rows[offset:offset+SEARCH_PAGE]
    coverage={"eligible_clips":len(rows),"candidate_offset":offset,"attempted_clips":len(page),
              "scored_clips":0,"next_offset":offset+len(page) if offset+len(page)<len(rows) else None,
              "scope":"retained_native_scan_intervals"}
    result={"clip_matches":[],"coverage":{"clip":coverage},"warnings":warnings}
    if not page:
        if not rows:
            warnings.append("No retained clip candidates in this interval; observe the relevant video range first.")
        return result
    media=cached_media(source,directory)
    if media is None:
        warnings.append("Acquired video has expired from cache; observe this range again before searching.")
        return result
    if reference is not None:
        a,b=map(float,reference)
        if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b and b-a<=12):
            raise vr.VideoError("Reference clip must be a nonempty interval of at most 12 seconds.")
        ref=sample_many(media,[(a,b,None)])[0]
        if ref is None or ref["distinct_frames"]<2:
            warnings.append("Reference contains fewer than two observed frames.")
            return result
        ref_features=features(ref["images"])
        coverage["reference"]=[a,b]
        coverage["reference_coordinate_space"]="display_frame"
    else:
        path=model_path()
        if path is None:
            warnings.append("No complete local X-CLIP weights. Reference-clip matching remains available.")
            return result
        if not query or not query.isascii():
            warnings.append("Use an English visual action description for X-CLIP clip retrieval.")
            return result
    candidates=[]
    for i in range(0,len(page),8):
        batch=page[i:i+8]
        windows=[(r["start"],r["end"],json.loads(r["data"]).get("roi")) for r in batch]
        decoded=sample_many(media,windows)
        valid=[(r,s) for r,s in zip(batch,decoded) if s and s["distinct_frames"]>=2]
        if not valid:
            continue
        try:
            if reference is None:
                values,new=_semantic_scores(db,[s for _,s in valid],query,path)
                coverage["new_scores"]=coverage.get("new_scores",0)+new
            else:
                values=[compare(ref_features,features(s["images"])) for _,s in valid]
        except Exception as exc:
            warnings.append("Clip scoring unavailable: "+str(exc)[:400])
            break
        for (r,s),value in zip(valid,values):
            if reference is None:
                match={"method":"xclip-video-text","cosine":round(float(value),6)}
                rank=-float(value)
            else:
                match={"method":"ordered_appearance_signed_flow_dtw",**value}
                rank=value["distance"]
            candidates.append((rank,r,{k:v for k,v in s.items() if k!="images"},match))
    candidates.sort(key=lambda x:(x[0],x[1]["start"],x[1]["end"]))
    coverage["scored_clips"]=len(candidates)
    for _,row,sample,match in candidates[:min(limit,12)]:
        item=_brief(row,directory)
        item.update(match=match,frame_times=[f["actual_time"] for f in sample["frames"]],
                    distinct_frames=sample["distinct_frames"],missing_targets=sample["missing_targets"])
        result["clip_matches"].append(item)
    coverage["complete"]=offset==0 and len(candidates)==len(rows)
    return result


def observe_sequence(source,start,end,roi,cache_dir=None,cookiefile=None):
    """Return actual chronological frames and per-pair signed flow measurements."""
    import numpy as np
    import motion_evidence as visual
    from sensory_window import contact_sheet
    if not 0<=start<end or end-start>12.000001:
        raise vr.VideoError("Use a sequence interval of at most 12 seconds.")
    src,local,directory,folder=visual._entry(source,cache_dir,cookiefile,["sequence-v5",start,end,roi])
    hit=visual._cached(folder)
    if (hit is not None and all(Path(hit.get("temporal",{}).get(k,"")).is_file() for k in ("preview","fields"))
            and (not hit["temporal"].get("phase_preview") or Path(hit["temporal"]["phase_preview"]).is_file())
            and (not hit["temporal"].get("structure",{}).get("preview") or Path(hit["temporal"]["structure"]["preview"]).is_file())):
        return hit
    media=visual._media(src,local,directory,cookiefile)
    from continuous_observation import scan_video
    from temporal_projection import Projection
    projection=Projection(roi)
    scan=scan_video(media,start,end,roi,on_frame=projection.add)
    temporal=projection.finish(folder,scan["scan"],end)
    # Short movements get a denser grid; longer ones still have chronological
    # context. Use the native-frame scanner as the source of detected changes.
    count=min(16,max(8,math.ceil((end-start)/.12)))
    selected={}
    def add(image,info):
        key=(info["stream_index"],info["pts"],info["time_base"])
        selected[key]=(image,info)
    if scan["scan"]["decoded_frames"]<=24:
        with closing(decoder.iter_native(media,start,end)) as seq:
            for frame,info in seq:
                add(_pixel_image(frame,roi,960),info)
        missing=0
    else:
        sample=sample_many(media,[(start,end,roi)],count=count,edge=960)[0]
        if sample is None:
            raise vr.VideoError("No decoded sequence frames.")
        # Include exact frames from the native change scan before filling
        # remaining slots with the uniform chronological grid.
        peaks=[r["presentation_time"] for r in scan["chosen"] if r.get("detail")][:8]
        with closing(decoder.iter_exact(media,peaks)) as seq:
            for frame,info in seq:
                add(_pixel_image(frame,roi,960),info)
        for image,info in zip(sample["images"],sample["frames"]):
            add(image,info)
        missing=sample["missing_targets"]
    images=[]
    records=[]
    for image,info in sorted(selected.values(),key=lambda x:x[1]["actual_time"]):
        images.append(image)
        path=folder/f"sample-{len(records):04d}.jpg"
        visual._save(image,path)
        records.append({**info,"time":info["actual_time"],"path":str(path),
                        "width":image.width,"height":image.height})
    steps=[]
    if len(images)>1:
        f=features(images)
        for i,(flow,mag) in enumerate(zip(f["flow"],f["magnitude"])):
            a,b=records[i]["actual_time"],records[i+1]["actual_time"]
            steps.append({"start":a,"end":b,"flow_grid_xy":flow.round(6).tolist(),
                          "mean_dx_fraction":round(float(flow[:,:,0].mean()),6),
                          "mean_dy_fraction":round(float(flow[:,:,1].mean()),6),
                          "p90_displacement_fraction":round(mag,6)})
    trace_path=folder/"scan-trace.json"
    vr.write_json(trace_path,{"columns":scan["trace_columns"],"rows":scan["trace"],"scan":scan["scan"]})
    return visual._finish(folder,{"source":src,"kind":"sequence","start":start,"end":end,
                "roi":roi,"frames":records,"motion_steps":steps,
                "distinct_frames":len(records),"requested_samples":count,
                "missing_targets":missing,"scan":scan["scan"],"scan_trace":str(trace_path),
                "change_events":scan["events"],"change_event_count":len(scan["events"]),
                "warnings":[] if scan["scan"]["complete"] else ["Native frame scan may be incomplete."],
                "preview":contact_sheet(records,folder/"preview.jpg"),"temporal":temporal,
                "note":"Ordered decoded samples and signed optical flow between them. Displacement is in the resized image grid, not physical velocity. Camera motion, cuts and occlusion can invalidate flow."})


def native_frame_page(source,start,end,cache_dir=None,cookiefile=None,max_edge=1280,roi=None):
    """Read successive actual presentation frames, without sampling or inference."""
    import motion_evidence as visual
    if not 0<=start<end<=7*86400 or not 160<=max_edge<=1920:
        raise vr.VideoError("Provide a valid interval and max_width of 160–1920.")
    if roi is not None:
        roi=visual._roi(roi)
    src,local,directory,folder=visual._entry(source,cache_dir,cookiefile,
                         ["native-frame-page-v1",start,end,max_edge,roi])
    hit=visual._cached(folder)
    if hit is not None:
        return hit
    media=visual._media(src,local,directory,cookiefile)
    stats={}
    records=[]
    continuation=None
    last_end=None
    with closing(decoder.iter_native(media,start,end,stats)) as seq:
        for frame,info in seq:
            if len(records)>=24:
                # Include the first unreturned PTS on the following page.
                continuation=max(0.,math.nextafter(info["actual_time"],-math.inf))
                break
            image=_pixel_image(frame,roi,max_edge)
            path=folder/f"sample-{len(records):04d}.jpg"
            visual._save(image,path)
            records.append({**info,"time":info["actual_time"],"path":str(path),
                            "width":image.width,"height":image.height})
            last_end=stats.get("last_frame_end")
    complete=continuation is None and bool(stats.get("reached_boundary")) and not stats.get("missing_pts")
    result={"source":src,"kind":"native_frames","start":start,"end":end,
            "roi":roi,"frames":records,"distinct_frames":len(records),
            "complete":complete,"missing_pts":stats.get("missing_pts",0),
            "observed_first":records[0]["actual_time"] if records else None,
            "observed_last":records[-1]["actual_time"] if records else None,
            "observed_last_end":last_end,
            "note":"Each returned image is an actual decoded frame, in presentation order. No sparse sampling or recognition. Continue at next_start for the same requested end."}
    if continuation is not None:
        result["next_start"]=continuation
    elif not complete:
        result["warnings"]=["Requested native frame coverage may be incomplete."]
    return visual._finish(folder,result)
