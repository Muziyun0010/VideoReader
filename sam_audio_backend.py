"""Optional prompted SAM-Audio inference; no automatic installation/downloads."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import video_reader as vr


def _find_dir(config_key,env,names,required,repos=()):
    from audio_sources import _configured,_roots
    explicit=_configured(config_key,env)
    paths=[explicit] if explicit else [p/n for p in _roots() for n in names]
    if not explicit and importlib.util.find_spec("huggingface_hub"):
        from huggingface_hub import try_to_load_from_cache
        for repo in repos:
            found=try_to_load_from_cache(repo,required[-1])
            if isinstance(found,str):
                paths.append(Path(found).parent)
    return next((p.resolve() for p in paths if p and all(
        (p/n).is_file() and (p/n).stat().st_size>0 for n in required)),None)


def model_paths():
    model=_find_dir("sam_audio_model","VIDEO_READER_SAM_AUDIO_MODEL",
        ("sam-audio-small-tv","sam-audio-small"),("config.json","checkpoint.pt"),
        ("facebook/sam-audio-small-tv","mrfakename/sam-audio-small-tv",
         "facebook/sam-audio-small","mrfakename/sam-audio-small"))
    text=_find_dir("sam_audio_t5","VIDEO_READER_SAM_AUDIO_T5",
        ("t5-base",),("config.json","spiece.model","tokenizer.json","model.safetensors"),
        ("google-t5/t5-base","t5-base"))
    return model,text


def availability():
    model,text=model_paths()
    from audio_sources import _configured
    compat=_configured("sam_audio_compat_dir","VIDEO_READER_SAM_AUDIO_COMPAT_DIR")
    missing=[n for n in ("sam_audio","torch","torchaudio","torchvision","torchdiffeq",
                        "transformers","dacvae","soundfile","matplotlib","einops","timm")
             if importlib.util.find_spec(n) is None]
    return {"status":"ready" if model and text and not missing else "needs_setup",
            "optional":True,"missing_packages":missing,
            "local_weights":{"separator":str(model) if model else None,
                             "text_encoder":str(text) if text else None},
            "weights_missing":not(model and text),
            "compatibility_checkout":str(compat) if compat else None,
            "note":"Explicit local backend only. Readiness is not an inference test."}


def prompt(source,directory,a,b,query,roi,anchor,reference):
    """Reuse the caller's actual text, visual region, or retained track."""
    from goal_observation import _resolve
    from visual_evidence import crop_bounds
    query=query.strip() if isinstance(query,str) else ""
    if len(query)>200:
        raise vr.VideoError("Sound description must be at most 200 characters.")
    if roi is not None and anchor is not None:
        raise vr.VideoError("Choose a fixed region or a retained object track.")
    if roi is not None:
        crop_bounds(roi,100,100)
        roi=[float(v) for v in roi]
    if reference is not None:
        if not isinstance(reference,(list,tuple)) or len(reference)!=2:
            raise vr.VideoError("A positive sound span contains two source timestamps.")
        lo,hi=map(float,reference)
        if not math.isfinite(lo) or not math.isfinite(hi) or not a<=lo<hi<=b+1e-7:
            raise vr.VideoError("Positive sound span must be inside the separation interval.")
        reference=[lo-a,hi-a]
    if not query and roi is None and anchor is None and reference is None:
        raise vr.VideoError("Provide a sound description, positive time span, or visual target.")
    samples=[]
    if anchor is not None:
        target=_resolve(directory,anchor)
        if target["kind"]!="object" or not target["samples"]:
            raise vr.VideoError("Visual audio separation requires a retained object trajectory.")
        keys=("start","roi","status","needs_reconfirmation","coordinate_space",
              "observation_roi","mask_contours_normalized")
        samples=[{k:r[k] for k in keys if k in r} for r in target["samples"]
                 if a-.25<=r["start"]<=b+.25]
        if not samples:
            raise vr.VideoError("No retained target observations near this interval.")
    return {"description":query,"roi":roi,"anchor":anchor,"positive_span":reference,
            "track_samples":samples}


def _masked_video(media,a,b,p):
    import cv2
    import numpy as np
    import torch
    from temporal_evidence import sample_many
    from goal_observation import _display_roi
    from visual_evidence import crop_bounds
    count=max(1,min(96,math.ceil((b-a)*8)))
    sample=sample_many(media,[(a,b,None)],count=count,edge=384)[0]
    if sample is None:
        raise vr.VideoError("No video frames available for the visual prompt.")
    frames=[]
    actual=[]
    masked=contour_count=0
    for i,(image,info) in enumerate(zip(sample["images"],sample["frames"])):
        # The upstream processor consumes a uniformly ordered tensor. Use
        # the actual sampled PTS to select a track mask and disclose gaps.
        t=info["actual_time"]
        expected=a+(b-a)*(i+.5)/count
        rgb=np.asarray(image.convert("RGB").resize((384,384))).copy()
        mask=np.zeros(rgb.shape[:2],np.uint8)
        if abs(t-expected)<=.25:
            row=None
            box=p["roi"]
            if p["anchor"] is not None:
                row=min(p["track_samples"],key=lambda r:abs(r["start"]-t))
                box=_display_roi(row) if abs(row["start"]-t)<=.25 else None
            if box is not None:
                polygons=(row or {}).get("mask_contours_normalized") or []
                if polygons:
                    outer=(row or {}).get("observation_roi") if row.get("coordinate_space")=="selected_region" else None
                    for polygon in polygons:
                        pts=np.asarray(polygon,np.float32)
                        if outer:
                            pts=pts*np.asarray(outer[2:])+np.asarray(outer[:2])
                        pts=np.round(pts*np.array([383,383])).astype(np.int32)
                        if len(pts)>=3:
                            cv2.fillPoly(mask,[pts],1)
                    contour_count+=int(mask.any())
                if not mask.any():
                    x,y,x1,y1=crop_bounds(box,384,384)
                    mask[y:y1,x:x1]=1
        # SAM-Audio's visual prompt convention blacks out the target.
        if mask.any():
            masked+=1
            rgb[mask.astype(bool)]=0
        frames.append(torch.from_numpy(rgb).permute(2,0,1).contiguous())
        actual.append(t)
    if not masked:
        raise vr.VideoError("No usable visual target mask in the requested interval.")
    return torch.stack(frames),{"frame_times":actual,"masked_frames":masked,
            "contour_frames":contour_count,"rectangle_frames":masked-contour_count,
            "unprompted_frames":len(frames)-masked,"missing_sample_targets":sample["missing_targets"]}


def _classes():
    """Use upstream or the explicitly configured community Windows import layer."""
    from audio_sources import _configured
    compat=_configured("sam_audio_compat_dir","VIDEO_READER_SAM_AUDIO_COMPAT_DIR")
    if compat is not None:
        import sys
        if not (compat/"sam_audio_comfy"/"runtime.py").is_file():
            raise vr.VideoError("Configured SAM-Audio compatibility checkout is incomplete.")
        sys.path.insert(0,str(compat.resolve()))
        try:
            from sam_audio_comfy.runtime import import_sam_audio
            return import_sam_audio()
        finally:
            sys.path.pop(0)
    from sam_audio import SAMAudio,SAMAudioProcessor
    return SAMAudio,SAMAudioProcessor


def _load(model_path,text_path,device,identity):
    import torch
    from model_runtime import POOL,GIB
    def create():
        SAMAudio,Processor=_classes()
        cfg=vr.load_json(model_path/"config.json")
        if cfg["text_encoder"]["name"]!="t5-base":
            raise vr.VideoError("This adapter expects a SAM-Audio checkpoint using T5-base.")
        cfg["text_encoder"]["name"]=str(text_path)
        # The user supplies the prompt; no extra ranker/span-predictor weights.
        cfg.update(text_ranker=None,visual_ranker=None,span_predictor=None)
        state=torch.load(str(model_path/"checkpoint.pt"),map_location="cpu",
                         weights_only=True,mmap=True)
        model=SAMAudio(SAMAudio.config_cls(**cfg))
        model.load_state_dict(state,strict=True)
        del state
        return model.to(device).eval(),Processor.from_pretrained(str(model_path))
    return POOL.get("sam-audio",(identity,device),device,create,
                    estimated=int(sum(s for _,s,_ in identity)*1.2),workspace=2*GIB)


def split(pcm,rate,model_path,text_path,p,visual=None):
    import numpy as np
    import torch
    from audio_sources import _resample
    from model_runtime import file_identity
    from audio_sources import _config
    device=_config().get("sam_audio_device","auto")
    if device not in ("auto","cuda","cpu"):
        raise vr.VideoError("sam_audio_device must be auto, cuda or cpu.")
    device=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    if device=="cuda" and not torch.cuda.is_available():
        raise vr.VideoError("CUDA is unavailable for SAM-Audio.")
    identity=file_identity(model_path/"checkpoint.pt",model_path/"config.json",
        *(text_path/n for n in ("config.json","model.safetensors","spiece.model","tokenizer.json")))
    model,processor=_load(model_path,text_path,device,identity)
    sr=int(model.sample_rate)
    mono=pcm.mean(axis=1)
    channel=None
    if np.sqrt(np.mean(mono**2))<.1*np.sqrt(np.mean(pcm**2)):
        channel=int(np.argmax(np.mean(pcm**2,axis=0)))+1
        mono=pcm[:,channel-1]
    mono=_resample(mono,rate,sr)
    span=p["positive_span"]
    anchors=[[("+",span[0],span[1])]] if span else None
    batch=processor(descriptions=[p["description"]],
        audios=[torch.from_numpy(np.ascontiguousarray(mono))[None]],
        anchors=anchors,masked_videos=[visual] if visual is not None else None).to(device)
    devices=[torch.cuda.current_device()] if device=="cuda" else []
    with torch.inference_mode(),torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        result=model.separate(batch,predict_spans=False,reranking_candidates=1)
    stems=[]
    for label,values in (("target_candidate",result.target),("residual_candidate",result.residual)):
        y=values[0].detach().float().cpu().numpy().reshape(-1)
        if not len(mono)<=len(y)<=len(mono)+int(processor.audio_hop_length) or not np.isfinite(y).all():
            raise vr.VideoError("Unexpected SAM-Audio output duration or values.")
        stems.append((label,y[:len(mono),None]))
    return stems,sr,mono[:,None],{"method":"Meta SAM-Audio","model":model_path.name,
        "device":device,"estimated_source_count":2,"input_channel":channel or "mono_mix",
        "description":p["description"],"positive_span_relative":span,
        "visual_prompt":visual is not None,"seed":0}
