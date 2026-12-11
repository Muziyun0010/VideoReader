"""Local visual observations using the existing PyAV/OpenCV engines.

No object/identity classifier or captioning model. All rectangles are
normalized to the displayed (rotation-corrected) frame.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path

import frame_decode as decoder
import video_reader as vr
from visual_evidence import crop_bounds

SCHEMA = 2


def _entry(source, cache_dir, cookiefile, settings):
    src, local, directory = vr.source_cache(source, vr.cache_root(cache_dir))
    key = hashlib.sha256(json.dumps(["visual-v1", *settings], sort_keys=True).encode()).hexdigest()[:16]
    folder = directory / "visual" / key
    folder.mkdir(parents=True, exist_ok=True)
    return src, local, directory, folder


def _cached(folder):
    p = folder / "manifest.json"
    if p.is_file():
        try:
            result = vr.load_json(p)
            if result.get("schema") != SCHEMA:
                return None
            # Verify all generated images referenced by the result.
            paths = [x["path"] for x in result.get("frames", [])]
            if result.get("preview"):
                paths.append(result["preview"])
            if result.get("scan_trace"):
                paths.append(result["scan_trace"])
            if all(Path(x).is_file() and Path(x).stat().st_size > 0 for x in paths):
                vr.cache.touch_result(result)
                return result
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return None


def _finish(folder, result):
    result["schema"] = SCHEMA
    result["manifest"] = str(folder / "manifest.json")
    vr.write_json(Path(result["manifest"]), result)
    vr.cache.touch_result(result)
    return result


def _media(src, local, directory, cookiefile):
    if not decoder.has_pyav():
        raise vr.VideoError("Visual observations require the existing PyAV and Pillow packages.")
    vr.metadata(src, local, directory, cookiefile)
    return vr.acquire_media(src, local, directory, "video", cookiefile)


def _save(image, path):
    tmp = path.with_suffix(".tmp.jpg")
    image.save(tmp, format="JPEG", quality=92)
    tmp.replace(path)


def _roi(roi):
    # Validate normalized values without requiring the actual source dimensions.
    if roi is None:
        raise vr.VideoError("Provide a normalized region [x,y,width,height].")
    crop_bounds(roi, 100, 100)
    return [float(v) for v in roi]


def crop_frames(source, times, roi, cache_dir=None, max_edge=1920, cookiefile=None):
    """Decode at source resolution, crop before any resize; never upscale."""
    roi = _roi(roi)
    if not 1 <= len(times) <= 24 or any(not math.isfinite(t) or not 0 <= t < 7*86400 for t in times):
        raise vr.VideoError("Provide 1–24 valid timestamps.")
    if not 160 <= max_edge <= 4096:
        raise vr.VideoError("max_edge must be 160–4096.")
    requests = [(float(t), round(t*1000)) for t in times]
    src,local,directory,folder = _entry(source,cache_dir,cookiefile,
                                      ["crop", [t for t,_ in requests], roi, max_edge])
    hit = _cached(folder)
    if hit is not None:
        return hit
    media = _media(src,local,directory,cookiefile)
    from PIL import Image
    records = {}
    last_key, image = None, None
    with closing(decoder.iter_pyav(media, {ms for _,ms in requests})) as sequence:
        for ms,frame,info in sequence:
            key = (info["stream_index"],info["pts"],info["time_base"])
            if key != last_key:
                image,_ = decoder.frame_image(frame)
                last_key = key
            w,h = image.size
            bounds = crop_bounds(roi,w,h)
            region = image.crop(bounds)
            native = region.size
            region.thumbnail((max_edge,max_edge),Image.Resampling.LANCZOS)
            path = folder / f"crop-{ms:012d}.jpg"
            _save(region,path)
            records[ms] = {**info, "request_ms":ms, "path":str(path),
                           "source_display_size":[w,h], "source_crop_pixels":list(bounds),
                           "native_crop_size":list(native), "output_size":list(region.size)}
    return _finish(folder,{"source":src,"kind":"crop","roi":roi,
                           "frames":[{"time":t,"requested_time":t,**records[ms]} for t,ms in requests],
                           "note":"Source pixels cropped before resizing; no upscaling or invented detail."})


def _targets(start,end,step,max_seconds,max_count):
    if not all(math.isfinite(t) for t in (start,end,step)) or not (
        0<=start<end<=7*86400 and end-start<=max_seconds and .025<=step<=5):
        raise vr.VideoError(f"Use a valid interval of at most {max_seconds}s and step 0.025–5s.")
    count = math.ceil((end-start)/step)
    if count>max_count:
        raise vr.VideoError(f"At most {max_count} samples; reduce interval or sampling rate.")
    return sorted({round((start+i*step)*1000) for i in range(count)
                   if start+i*step<end})


def _samples(media, targets, end, max_edge):
    """Only convert distinct decoded frames. Actual PTS may differ from grid."""
    import cv2
    import numpy as np
    last = None
    with closing(decoder.iter_pyav(media,targets,allow_partial=True)) as sequence:
        for ms,frame,info in sequence:
            if info["actual_time"] >= end:
                break
            key = (info["stream_index"], info["pts"], info["time_base"])
            if key == last:
                continue
            last = key
            image,_ = decoder.frame_image(frame,max_edge,max_edge)
            bgr = cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
            yield {"requested_time":ms/1000,**info}, bgr


def _cut_detector(step):
    try:
        from scenedetect import ContentDetector, FrameTimecode
    except ImportError:
        return None
    detector = ContentDetector(threshold=27.0,min_scene_len=1)
    return lambda i,bgr: bool(detector.process_frame(FrameTimecode(i,fps=1/step),bgr))


def _shot_scan(media, start, end):
    """Detect shot-change candidates from native video frames, not sparse samples."""
    try:
        from scenedetect import detect, AdaptiveDetector
        scenes=detect(str(media),AdaptiveDetector(),start_time=float(start),
                      end_time=float(end),start_in_scene=True,show_progress=False,backend="pyav")
        return {"method":"PySceneDetect AdaptiveDetector / PyAV",
                "boundaries":[float(a.seconds) for a,_ in scenes[1:] if start<float(a.seconds)<end],
                "status":"measured"}
    except Exception as exc:
        return {"method":"PySceneDetect AdaptiveDetector / PyAV","boundaries":[],
                "status":"unavailable","warning":str(exc)}


def _crossed_boundary(scan, before, now):
    return any(before<t<=now+1e-6 for t in scan["boundaries"])


def _camera_fit(previous, current):
    """Fit dominant frame transform with OpenCV feature tracking + RANSAC."""
    import cv2
    import numpy as np
    height,width=previous.shape
    points=cv2.goodFeaturesToTrack(previous,maxCorners=400,qualityLevel=.01,minDistance=7,blockSize=5)
    if points is None or len(points)<12:
        return None,{"valid":False,"reason":"insufficient_features"}
    next_points,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None)
    if next_points is None or ok is None:
        return None,{"valid":False,"reason":"feature_tracking_failed"}
    back,ok_back,_=cv2.calcOpticalFlowPyrLK(current,previous,next_points,None)
    if back is None or ok_back is None:
        return None,{"valid":False,"reason":"feature_tracking_failed"}
    a=points.reshape(-1,2)
    b=next_points.reshape(-1,2)
    good=(ok.ravel()!=0)&(ok_back.ravel()!=0)&(np.linalg.norm(a-back.reshape(-1,2),axis=1)<1.5)
    a,b=a[good],b[good]
    if len(a)<12:
        return None,{"valid":False,"reason":"insufficient_consistent_features","matches":len(a)}
    matrix,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.0,
                                                maxIters=1000,confidence=.99)
    if matrix is None or inliers is None:
        return None,{"valid":False,"reason":"affine_fit_failed","matches":len(a)}
    good=inliers.ravel().astype(bool)
    n=int(good.sum())
    ratio=n/len(a)
    coverage=float(cv2.contourArea(cv2.convexHull(a[good]))) / (width*height) if n>=3 else 0.0
    scale=float(math.hypot(matrix[0,0],matrix[1,0]))
    valid=bool(n>=12 and ratio>=.55 and coverage>=.10 and .75<=scale<=1.33 and np.isfinite(matrix).all())
    result={"valid":valid,"matches":len(a),"inliers":n,"inlier_fraction":round(ratio,4),
            "feature_hull_fraction":round(coverage,4)}
    if not valid:
        result["reason"]="weak_or_local_transform"
        return None,result
    result.update(matrix=matrix.tolist(),scale=round(scale,6),
                  rotation_degrees=round(math.degrees(math.atan2(matrix[1,0],matrix[0,0])),4),
                  translation_pixels=[round(float(matrix[0,2]),4),round(float(matrix[1,2]),4)])
    return matrix,result


def motion_pair(previous,current,dt):
    """Dense Farneback flow and residual after dominant affine compensation."""
    import cv2
    import numpy as np
    a=cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    h,w=a.shape
    flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)
    raw=np.linalg.norm(flow,axis=2)
    matrix,fit=_camera_fit(a,b)
    yy,xx=np.indices((h,w),dtype=np.float32)
    residual=flow.copy()
    valid=np.ones((h,w),dtype=bool)
    if matrix is not None:
        tx=matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2]
        ty=matrix[1,0]*xx+matrix[1,1]*yy+matrix[1,2]
        residual[:,:,0]-=tx-xx
        residual[:,:,1]-=ty-yy
        valid=(tx>=0)&(tx<w-1)&(ty>=0)&(ty<h-1)
    mag=np.linalg.norm(residual,axis=2)
    threshold=max(1.0,max(h,w)/480*1.5)
    mask=((mag>=threshold)&valid).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    regions=[]
    for x,y,rw,rh,area in sorted(stats[1:].tolist(),key=lambda r:r[4],reverse=True)[:8]:
        if area<max(9,.001*w*h):
            continue
        regions.append({"roi":[round(x/w,6),round(y/h,6),round(rw/w,6),round(rh/h,6)],
                        "area_fraction":round(area/(w*h),6)})
    p90=lambda arr:round(float(np.percentile(arr,90)),5) if arr.size else None
    r90=p90(mag[valid])
    raw90=p90(raw)
    # Optical flow is displacement between two samples, not physical velocity.
    return {"raw_flow_p90_px":raw90,"residual_flow_p90_px":r90 if matrix is not None else None,
            "flow_p90_diagonals_per_second":round(raw90/(math.hypot(w,h)*dt),6),
            "motion_fraction":round(float(mask.sum()/max(1,int(valid.sum()))),6),
            "motion_threshold_px":round(threshold,4),
            "region_basis":"dominant-transform-residual" if matrix is not None else "raw-flow",
            "global_transform":fit,"regions":regions}


def _preview_image(bgr,label,regions):
    from PIL import Image,ImageDraw
    import cv2
    image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    draw=ImageDraw.Draw(image)
    w,h=image.size
    for region in regions:
        x0,y0,x1,y1=crop_bounds(region,w,h)
        draw.rectangle((x0,y0,x1-1,y1-1),outline="#ffce52",width=max(2,w//240))
    # A separate caption strip never covers the top of a tracked region.
    panel=Image.new("RGB",(w,h+22),"#111111")
    panel.paste(image,(0,22))
    ImageDraw.Draw(panel).text((4,4),label,fill="white")
    return panel


def _sheet(panels,folder):
    if not panels:
        return None
    from PIL import Image,ImageOps
    cols=min(3,len(panels))
    rows=math.ceil(len(panels)/cols)
    cw,ch=320,320
    result=Image.new("RGB",(cols*cw,rows*ch),"#111111")
    for i,panel in enumerate(panels):
        image=ImageOps.contain(panel,(cw-8,ch-8))
        x=i%cols*cw+(cw-image.width)//2
        y=i//cols*ch+(ch-image.height)//2
        result.paste(image,(x,y))
    path=folder/"preview.jpg"
    _save(result,path)
    return str(path)


def scan_motion(source,start,end,step=.25,cache_dir=None,max_edge=480,cookiefile=None,roi=None):
    targets=_targets(start,end,step,60,360)
    if not 160<=max_edge<=960:
        raise vr.VideoError("Motion analysis max_edge must be 160–960.")
    roi=_roi(roi) if roi is not None else None
    settings=["motion",start,end,step,max_edge]
    if roi is not None:
        settings+=["roi",roi]
    src,local,directory,folder=_entry(source,cache_dir,cookiefile,settings)
    hit=_cached(folder)
    if hit is not None:
        return hit
    media=_media(src,local,directory,cookiefile)
    cut=_cut_detector(step)
    previous=None
    prev_info=None
    rows=[]
    candidates=[]
    first=None
    n=0
    with closing(_samples(media,targets,end,max_edge)) as sequence:
        for info,bgr in sequence:
            if roi is not None:
                h,w=bgr.shape[:2]
                x0,y0,x1,y1=crop_bounds(roi,w,h)
                bgr=bgr[y0:y1,x0:x1].copy()
                if min(bgr.shape[:2])<16:
                    raise vr.VideoError("The selected motion region is too small at this resolution.")
            now=info["actual_time"]
            if first is None:
                first=now
            is_cut=cut(n,bgr) if cut is not None else False
            n+=1
            if previous is not None:
                before=prev_info["actual_time"]
                row={"start":before,"end":now,"start_pts":prev_info["pts"],"end_pts":info["pts"],
                     "start_time_base":prev_info["time_base"],"end_time_base":info["time_base"],
                     "timeline_origin":info["timeline_origin"],"size":[bgr.shape[1],bgr.shape[0]]}
                if previous.shape!=bgr.shape or now<=before:
                    row.update(status="discontinuity")
                else:
                    row.update(status="cut_candidate" if is_cut else "measured",
                               **motion_pair(previous,bgr,now-before))
                    if is_cut:
                        row["warning"]="High sampled content change; flow is unreliable across a possible cut."
                    elif row["regions"]:
                        score=row["motion_fraction"]
                        if len(candidates)<6 or score>min(x[0] for x in candidates):
                            panel=_preview_image(previous,f"{before:.3f}s - {now:.3f}s",
                                                 [x["roi"] for x in row["regions"]])
                            candidates.append((score,before,panel))
                            candidates=sorted(candidates,key=lambda x:x[0],reverse=True)[:6]
                rows.append(row)
            previous,prev_info=bgr,info
    if n<2:
        raise vr.VideoError("At least two distinct decoded frames are required for motion.")
    return _finish(folder,{"source":src,"kind":"motion","method":"OpenCV Farneback + LK/RANSAC",
                           "roi":roi,"coordinate_space":"selected_region" if roi is not None else "display_frame",
                           "start":start,"end":end,"requested_step":step,"requested_samples":len(targets),
                           "observed_frames":n,"observed_first":first,"observed_last":prev_info["actual_time"],
                           "cut_guard":cut is not None,"intervals":rows,
                           "preview":_sheet([x[2] for x in sorted(candidates,key=lambda x:x[1])],folder),
                           "note":"Regions are in the earlier frame. Dominant affine motion is a camera-motion candidate, not proof of camera movement. Sampled cut candidates may also be rapid motion; their flow is retained but marked unreliable. Cuts, occlusion, lighting, low texture and large jumps can invalidate flow."})


def _tracker(name):
    import cv2
    names=("CSRT","KCF","MIL") if name=="auto" else (name.upper(),)
    for key in names:
        if key not in ("CSRT","KCF","MIL"):
            continue
        for module in (cv2,getattr(cv2,"legacy",None)):
            create=getattr(module,f"Tracker{key}_create",None)
            if create:
                return create(),key
    raise vr.VideoError("Requested OpenCV tracker is unavailable. MIL is supported by the tested headless distribution; no weights are fetched.")


def track_region(source,start,end,roi,step=.1,cache_dir=None,max_edge=480,tracker="auto",cookiefile=None,
                 device="auto",corrections=None):
    """Prefer an available local SAM2; keep lightweight tracking as an alternative."""
    import sam_tracking
    if tracker not in ("auto","sam2","mil","kcf","csrt"):
        raise vr.VideoError("Choose auto, sam2, mil, kcf, or csrt.")
    if tracker=="sam2" or tracker=="auto" and sam_tracking.available():
        path=sam_tracking.model_path()
        if path is None:
            raise vr.VideoError("Local SAM 2.1 weights are not configured. See README; no automatic model downloads.")
        try:
            return sam_tracking.track(source,start,end,roi,step,cache_dir,max_edge,cookiefile,
                                      path,device,corrections)
        except Exception as exc:
            # A resource shortage is not a reason to silently downgrade
            # object tracking to an unrelated algorithm.
            import torch
            is_oom=isinstance(exc,(MemoryError,torch.cuda.OutOfMemoryError)) or "cuda out of memory" in str(exc).lower()
            if device!="auto" or not torch.cuda.is_available() or not is_oom:
                raise
            reason=str(exc)
        from model_runtime import POOL
        POOL.discard("sam2","cuda")
        result=sam_tracking.track(source,start,end,roi,step,cache_dir,max_edge,cookiefile,
                                  path,"cpu",corrections)
        return {**result,"device_fallback":reason}
    if corrections:
        raise vr.VideoError("Timed correction boxes require SAM2.")
    return _track_opencv(source,start,end,roi,step,cache_dir,max_edge,tracker,cookiefile)


def _track_opencv(source,start,end,roi,step=.1,cache_dir=None,max_edge=480,tracker="auto",cookiefile=None):
    """Follow a user-selected box in one shot; no semantic recognition or re-ID."""
    import cv2
    import numpy as np
    roi=_roi(roi)
    targets=_targets(start,end,step,30,360)
    if not 160<=max_edge<=960:
        raise vr.VideoError("Tracking max_edge must be 160–960.")
    src,local,directory,folder=_entry(source,cache_dir,cookiefile,["track-opencv-native-cut-v2",start,end,roi,step,max_edge,tracker])
    hit=_cached(folder)
    if hit is not None:
        return hit
    media=_media(src,local,directory,cookiefile)
    engine,algorithm=_tracker(tracker)
    cut_scan=_shot_scan(media,start,end)
    previous_time=None
    rows=[]
    panels=[]
    panel_times=[]
    last_valid=None
    stop="interval_end_or_eof"
    low_count=0
    reference=None
    first_shape=None
    preview_stride=max(1,math.ceil(len(targets)/6))
    with closing(_samples(media,targets,end,max_edge)) as sequence:
        for i,(info,bgr) in enumerate(sequence):
            now=info["actual_time"]
            h,w=bgr.shape[:2]
            row={"time":now,"requested_time":info["requested_time"],"pts":info["pts"],
                 "time_base":info["time_base"],"timeline_origin":info["timeline_origin"]}
            is_cut=previous_time is not None and _crossed_boundary(cut_scan,previous_time,now)
            previous_time=now
            if i==0:
                x0,y0,x1,y1=crop_bounds(roi,w,h)
                if min(x1-x0,y1-y0)<8:
                    raise vr.VideoError("Target is too small at analysis resolution; increase max_edge.")
                box=(x0,y0,x1-x0,y1-y0)
                initialized=engine.init(bgr,box)
                if initialized is False:
                    raise vr.VideoError("Tracker initialization failed.")
                first_shape=bgr.shape
                reference=cv2.cvtColor(bgr[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
                reference=cv2.resize(reference,(48,48),interpolation=cv2.INTER_AREA)
                row.update(status="initialized",roi=[x0/w,y0/h,(x1-x0)/w,(y1-y0)/h],
                           appearance_similarity=1.0)
            elif is_cut or bgr.shape!=first_shape:
                row.update(status="stopped",reason="native_shot_boundary_candidate" if is_cut else "resolution_change",roi=None)
                rows.append(row)
                stop=row["reason"]
                panels.append(_preview_image(bgr,f"{now:.3f}s {stop}",[]))
                panel_times.append(now)
                break
            else:
                ok,box=engine.update(bgr)
                if not ok:
                    row.update(status="lost",roi=None)
                    rows.append(row)
                    stop="tracker_lost"
                    panels.append(_preview_image(bgr,f"{now:.3f}s lost",[]))
                    panel_times.append(now)
                    break
                x,y,bw,bh=map(float,box)
                x0,y0=max(0,int(x)),max(0,int(y))
                x1,y1=min(w,math.ceil(x+bw)),min(h,math.ceil(y+bh))
                if x1-x0<4 or y1-y0<4:
                    row.update(status="lost",roi=None)
                    rows.append(row)
                    stop="invalid_box"
                    panels.append(_preview_image(bgr,f"{now:.3f}s invalid box",[]))
                    panel_times.append(now)
                    break
                patch=cv2.cvtColor(bgr[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
                patch=cv2.resize(patch,(48,48),interpolation=cv2.INTER_AREA)
                score=None
                if reference.std()>2 and patch.std()>2:
                    score=float(cv2.matchTemplate(patch,reference,cv2.TM_CCOEFF_NORMED)[0,0])
                low_count=low_count+1 if score is not None and score<.15 else 0
                row.update(status="uncertain" if low_count else "tracked_candidate",
                           roi=[round(x0/w,6),round(y0/h,6),round((x1-x0)/w,6),round((y1-y0)/h,6)],
                           appearance_similarity=round(score,5) if score is not None else None)
            rows.append(row)
            last_valid=(bgr,row)
            if i%preview_stride==0 or low_count>=3:
                panels.append(_preview_image(bgr,f"{now:.3f}s {row['status']}",[row["roi"]]))
                panel_times.append(now)
            if low_count>=3:
                stop="appearance_changed_or_drift"
                break
    if not rows:
        raise vr.VideoError("No decoded frame in tracking interval.")
    if last_valid and last_valid[1]["time"] not in panel_times:
        pixels,row=last_valid
        panel=_preview_image(pixels,f"{row['time']:.3f}s {row['status']}",[row["roi"]])
        if panel_times and panel_times[-1]>row["time"]:
            panels.insert(len(panels)-1,panel)
        else:
            panels.append(panel)
    return _finish(folder,{"source":src,"kind":"track","method":f"OpenCV Tracker{algorithm}",
                           "start":start,"end":end,"initial_roi":roi,"requested_step":step,
                           "requested_samples":len(targets),"observed_frames":len(rows),
                           "observed_first":rows[0]["time"],"observed_last":rows[-1]["time"],
                           "cut_guard":cut_scan["status"]=="measured","shot_scan":cut_scan,
                           "stop_reason":stop,"trajectory":rows,
                           "preview":_sheet(panels[:8],folder),
                           "note":"Boxes are tracking candidates, not object identities. Appearance similarity is advisory, not calibrated confidence. Shot candidates use the native frame sequence rather than sparse tracking samples. No cross-shot re-identification; inspect preview for drift."})
