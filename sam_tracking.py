"""Optional local SAM 2.1 streaming video segmentation via Transformers."""
from __future__ import annotations

from pathlib import Path
import os
import importlib.util
import math

REQUIRED = ("config.json", "processor_config.json", "preprocessor_config.json",
            "video_preprocessor_config.json", "model.safetensors")


def model_path():
    configured = os.environ.get("VIDEO_READER_SAM2_MODEL")
    base = Path(__file__).resolve().parent / "models" / "sam2.1-hiera-tiny"
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        candidates = [base]
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache("facebook/sam2.1-hiera-tiny", "model.safetensors")
            if isinstance(cached, str):
                candidates.append(Path(cached).parent)
        except ImportError:
            pass
    for p in candidates:
        if all((p / n).is_file() and (p / n).stat().st_size > 0 for n in REQUIRED):
            return p.resolve()
    return None


def available():
    return model_path() is not None and all(importlib.util.find_spec(n) is not None
                                            for n in ("torch", "transformers", "cv2"))


def identity(path):
    return [(n, (path/n).stat().st_size, (path/n).stat().st_mtime_ns) for n in REQUIRED]


def runtime(device):
    import torch
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Choose device auto, cpu, or cuda.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    return device, "bfloat16" if device == "cuda" and torch.cuda.is_bf16_supported() else "float32"


def load_model(path, file_identity, device, dtype):
    from model_runtime import POOL,GIB
    def load():
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        processor = Sam2VideoProcessor.from_pretrained(path, local_files_only=True)
        model = Sam2VideoModel.from_pretrained(path, local_files_only=True,
                                              use_safetensors=True, dtype=getattr(torch, dtype))
        return model.to(device).eval(), processor
    return POOL.get("sam2",(path,file_identity,device,dtype),device,load,
                    estimated=sum(s for _,s,_ in file_identity)*2,workspace=GIB)


class StreamingSAM2:
    def __init__(self, path, device):
        self.device, self.dtype = runtime(device)
        self.model, self.processor = load_model(str(path), tuple(identity(path)), self.device, self.dtype)
        self.session = None
        self.index = 0

    def _pixels(self, bgr):
        import cv2
        import torch
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        return self.processor(images=rgb,return_tensors="pt").pixel_values.to(
            device=self.device,dtype=getattr(torch,self.dtype))

    def features(self, bgr=None):
        """Unconditioned SAM image features, independent of video memory."""
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            if bgr is None:
                cached=self.session.cache.get_vision_features(self.index-1)
                raw=cached["vision_feats"] if cached else None
                if raw is None:
                    raise ValueError("No cached image features for reference frame.")
            else:
                raw=self.model.get_image_features(self._pixels(bgr),return_dict=True).fpn_hidden_states
            h,w=self.model.backbone_feature_sizes[-1]
            feature=raw[-1].permute(1,2,0).reshape(1,-1,h,w).float().to(self.device)
            return F.normalize(feature,dim=1)

    def observe(self, bgr, box=None):
        """Use the upstream streaming API; a new explicit box resets video memory."""
        import cv2
        import torch
        dtype = getattr(torch, self.dtype)
        height, width = bgr.shape[:2]
        with torch.inference_mode():
            if box is not None:
                self.session = self.processor.init_video_session(
                    inference_device=self.device, inference_state_device="cpu",
                    video_storage_device="cpu", processing_device="cpu", dtype=dtype)
                self.index = 0
                self.processor.add_inputs_to_inference_session(
                    inference_session=self.session, frame_idx=0, obj_ids=1,
                    input_boxes=[[list(box)]], original_size=(height, width))
            if self.session is None:
                raise ValueError("A starting region is required.")
            output = self.model(inference_session=self.session, frame_idx=self.index,
                                frame=self._pixels(bgr)[0])
            self.index += 1
            logits = self.processor.post_process_masks(
                [output.pred_masks.float()], original_sizes=[[height, width]], binarize=False)[0]
            mask = (logits.reshape(-1,height,width)[0]>0).detach().cpu().numpy()
            score = float(output.object_score_logits.reshape(-1)[0].detach().float().cpu())
            if not math.isfinite(score):
                raise ValueError("Non-finite SAM2 presence score.")
            return mask, score


def mask_details(mask):
    import cv2
    import numpy as np
    h,w=mask.shape
    ys,xs=np.nonzero(mask)
    if not len(xs):
        return None
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygons=[]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:4]:
        if cv2.contourArea(c)<4:
            continue
        eps=max(1.0,.003*cv2.arcLength(c,True))
        points=cv2.approxPolyDP(c,eps,True).reshape(-1,2)
        while len(points)>64:
            eps*=1.5
            points=cv2.approxPolyDP(c,eps,True).reshape(-1,2)
        if len(points)>=3:
            polygons.append([[round(float(x)/w,6),round(float(y)/h,6)] for x,y in points])
    return {"roi":[round(x0/w,6),round(y0/h,6),round((x1-x0)/w,6),round((y1-y0)/h,6)],
            "mask_area_fraction":round(len(xs)/(w*h),6),
            "centroid":[round(float(xs.mean())/w,6),round(float(ys.mean())/h,6)],
            "mask_contours_normalized":polygons}


def mask_preview(bgr,mask,row):
    import numpy as np
    from motion_evidence import _preview_image
    pixels=bgr.copy()
    if mask is not None:
        pixels[mask]=(pixels[mask].astype(np.float32)*.55+np.array([50,210,255])*.45).astype(np.uint8)
    return _preview_image(pixels,f"{row['time']:.3f}s {row['status']}",[row["roi"]] if row["roi"] else [])


def track(source,start,end,roi,step,cache_dir,max_edge,cookiefile,path,device,corrections):
    from contextlib import closing
    import video_reader as vr
    import motion_evidence as visual
    from visual_evidence import crop_bounds
    from object_reid import ReferenceMatcher
    roi=visual._roi(roi)
    targets=visual._targets(start,end,step,30,360)
    if not 160<=max_edge<=960:
        raise vr.VideoError("Tracking max_edge must be 160–960.")
    adjusted=[]
    for item in corrections or []:
        if not isinstance(item,dict) or "time" not in item or "roi" not in item:
            raise vr.VideoError("Each correction requires time and roi.")
        t=float(item["time"])
        if not math.isfinite(t) or not start<t<end:
            raise vr.VideoError("Correction must lie after start and before end.")
        adjusted.append({"time":t,"roi":visual._roi(item["roi"])})
    adjusted.sort(key=lambda r:r["time"])
    if len(adjusted)>8 or len({round(r["time"]*1000) for r in adjusted})!=len(adjusted):
        raise vr.VideoError("At most eight distinct correction timestamps.")
    targets=sorted(set(targets)|{round(r["time"]*1000) for r in adjusted})
    if len(targets)>360:
        raise vr.VideoError("At most 360 samples including corrections.")
    selected_device,dtype=runtime(device)
    src,local,directory,folder=visual._entry(source,cache_dir,cookiefile,
        # Preserve the existing always-enabled cache key.
        ["track-sam2-reference-v2",start,end,roi,step,max_edge,str(path),identity(path),selected_device,dtype,adjusted,True])
    hit=visual._cached(folder)
    if hit is not None:
        hit.pop("reidentification_enabled",None)
        return hit
    media=visual._media(src,local,directory,cookiefile)
    cut_scan=visual._shot_scan(media,start,end)
    engine=StreamingSAM2(path,selected_device)
    matcher=ReferenceMatcher(engine)
    rows=[]
    panels=[]
    panel_times=[]
    previous=None
    previous_shape=None
    previous_visible=False
    review=False
    searching=False
    last_search=-math.inf
    last_appearance=-math.inf
    identity_basis="explicit_reference"
    used=[]
    current=0
    stride=max(1,math.ceil(len(targets)/6))
    last=None
    stop="interval_end_or_eof"
    with closing(visual._samples(media,targets,end,max_edge)) as sequence:
        for i,(info,bgr) in enumerate(sequence):
            now=info["actual_time"]
            h,w=bgr.shape[:2]
            row={"time":now,"requested_time":info["requested_time"],"pts":info["pts"],
                 "time_base":info["time_base"],"timeline_origin":info["timeline_origin"]}
            cut=previous is not None and visual._crossed_boundary(cut_scan,previous,now)
            if cut:
                review=True
                row["shot_boundary_candidate"]=True
            box=None
            prompt_roi=roi if i==0 else None
            while current<len(adjusted) and round(adjusted[current]["time"]*1000)/1000<=now+1e-6:
                correction=adjusted[current]
                prompt_roi=correction["roi"]
                used.append({**correction,"actual_time":now})
                row["correction_requested_time"]=correction["time"]
                current+=1
            shape_changed=previous_shape is not None and bgr.shape!=previous_shape
            if shape_changed and prompt_roi is None and not matcher.anchors:
                row.update(status="stopped",reason="resolution_change",roi=None)
                rows.append(row)
                panels.append(mask_preview(bgr,None,row))
                stop="resolution_change"
                break
            if prompt_roi is not None:
                x0,y0,x1,y1=crop_bounds(prompt_roi,w,h)
                if min(x1-x0,y1-y0)<4:
                    raise vr.VideoError("Prompt box is too small at analysis resolution; increase max_edge.")
                box=(x0,y0,x1,y1)
                review=False
                searching=False
                identity_basis="explicit_reference"
            elif (cut or shape_changed) and matcher.anchors:
                searching=True
                last_search=-math.inf
            mask,score,details=None,None,None
            recovered=False
            if not searching:
                mask,score=engine.observe(bgr,box)
                details=mask_details(mask) if score>0 else None
                if box is not None and details:
                    row["reference_added"]=matcher.add(bgr,mask,now)
                if box is None and matcher.anchors:
                    if details and now-last_appearance>=1.0:
                        similarity=matcher.appearance(bgr,mask)
                        last_appearance=now
                        if similarity is not None:
                            row["reference_appearance_cosine"]=round(similarity,5)
                            if similarity<.55:
                                details=None
                                row["search_trigger"]="appearance_drift"
                    if details is None:
                        searching=True
                        last_search=-math.inf
                        row.setdefault("search_trigger","target_lost")
            if searching:
                mask,score,details=None,None,None
                if now-last_search>=.4-1e-6:
                    last_search=now
                    mask,score,result=matcher.reacquire(bgr)
                    row["reidentification"]=result
                    if result["status"]=="accepted":
                        details=mask_details(mask)
                        if details:
                            recovered=True
                            searching=False
                            review=False
                            identity_basis="automatic_reference_match"
                            last_appearance=now
                else:
                    row["reidentification"]={"status":"search_pending"}
            visible=details is not None
            row["object_score_logit"]=round(score,5) if score is not None else None
            if not visible:
                row.update(status="searching" if searching else "lost",roi=None,mask_area_fraction=0.0)
                review=True
            else:
                status=("reidentified" if recovered else "initialized" if i==0 else "corrected" if box is not None else
                        "reappeared_candidate" if not previous_visible else "tracked_candidate")
                row.update(status=status,**details)
            row["needs_reconfirmation"]=review
            row["identity_basis"]=identity_basis if visible else None
            rows.append(row)
            previous=now
            previous_shape=bgr.shape
            previous_visible=visible
            last=(bgr,mask if visible else None,row)
            if i%stride==0 or box is not None or recovered or (cut and not visible):
                panels.append(mask_preview(*last))
                panel_times.append(now)
    if not rows:
        raise vr.VideoError("No decoded frame in tracking interval.")
    if last and last[2]["time"] not in panel_times:
        panels.append(mask_preview(*last))
    if len(panels)>10:
        panels=panels[:9]+panels[-1:]
    return visual._finish(folder,{"source":src,"kind":"track","method":"Transformers SAM 2.1 video memory",
                           "backend":"sam2","model":path.name,"device":selected_device,"dtype":dtype,
                           "start":start,"end":end,"initial_roi":roi,"requested_step":step,
                           "requested_samples":len(targets),"observed_frames":len(rows),
                           "observed_first":rows[0]["time"],"observed_last":rows[-1]["time"],
                           "shot_scan":cut_scan,"stop_reason":stop,"trajectory":rows,
                           "reidentified_count":sum(r["status"]=="reidentified" for r in rows),
                           "reference_times":[a["time"] for a in matcher.anchors],
                           "corrections_used":used,"corrections_pending":adjusted[current:],
                           "preview":visual._sheet(panels,folder),
                           "note":"Automatic reidentification means an accepted visual-reference match, not a verified identity. Searches use explicit reference masks, global appearance matching and fresh SAM2 segmentation. Ambiguous matches remain searching; automatic matches do not update references. Matching scores are heuristic, not calibrated probabilities."})
