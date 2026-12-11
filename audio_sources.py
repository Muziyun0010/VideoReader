"""Local, goal-directed audio source separation.

Use existing Asteroid checkpoints for overlapping voices and sherpa-onnx UVR
for vocals/non-vocals. Never fetch weights or treat estimated stems as proof
of speaker identity. All returned times refer to the input excerpt.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import video_reader as vr

FOCUSES=("vocals","background","overlap","separate")
BASE=Path(__file__).resolve().parent/"models"
UVR_NAME="UVR_MDXNET_9482.onnx"
OVERLAP_REPO="JorisCos/ConvTasNet_Libri3Mix_sepclean_16k"


def _config():
    p=Path(__file__).resolve().parent/"video_reader.local.json"
    return vr.load_json(p) if p.is_file() else {}


def _roots():
    roots=[BASE]
    roots.extend(Path(x).expanduser() for x in
                 os.environ.get("VIDEO_READER_MODEL_DIRS","").split(os.pathsep) if x)
    # Reuse sibling models next to a configured local Whisper installation.
    asr=vr.configured_model()
    if asr and Path(asr).exists():
        roots.append(Path(asr).expanduser().resolve().parent)
    return list(dict.fromkeys(roots))


def _configured(key,env):
    value=os.environ.get(env) or _config().get(key)
    if value and not isinstance(value,str):
        raise vr.VideoError(f"{key} must be a local model path.")
    return Path(value).expanduser() if value else None


def overlap_path():
    explicit=_configured("speech_separator_model","VIDEO_READER_SPEECH_SEPARATOR_MODEL")
    paths=[explicit] if explicit else []
    if not explicit:
        for root in _roots():
            paths.extend(root/n for n in ("speech-separation","convnat","ConvTasNet_Libri3Mix_sepclean_16k"))
        try:
            from huggingface_hub import try_to_load_from_cache
            found=try_to_load_from_cache(OVERLAP_REPO,"pytorch_model.bin")
            if isinstance(found,str):
                paths.append(Path(found).parent)
        except ImportError:
            pass
    for p in paths:
        if p and p.is_file() and p.name=="pytorch_model.bin":
            p=p.parent
        if p and all((p/n).is_file() for n in ("pytorch_model.bin","config.json")):
            cfg=vr.load_json(p/"config.json")
            if cfg.get("model_name")=="ConvTasNet" and cfg.get("n_src") in (2,3) and cfg.get("sample_rate") in (8000,16000):
                return p.resolve()
    return None


def vocals_path():
    explicit=_configured("vocal_separator_model","VIDEO_READER_VOCAL_SEPARATOR_MODEL")
    if explicit:
        paths=[explicit]
    else:
        paths=[p for root in _roots() for p in
               (root/"source-separation"/UVR_NAME,root/UVR_NAME)]
    return next((p.resolve() for p in paths if p.is_file() and p.suffix.lower()==".onnx"),None)


def available():
    overlap=overlap_path()
    vocals=vocals_path()
    return {"overlap":str(overlap) if overlap else None,
            "vocals_background":str(vocals) if vocals else None}


def _identity(paths):
    return tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths)


def _resample(samples,source_rate,target_rate):
    import numpy as np
    from scipy.signal import resample_poly
    if source_rate==target_rate:
        return np.asarray(samples,dtype=np.float32)
    divisor=math.gcd(source_rate,target_rate)
    return resample_poly(samples,target_rate//divisor,source_rate//divisor,axis=0).astype(np.float32)


def _load_conv(path,identity,device):
    from model_runtime import POOL,GIB
    return POOL.get("voice-separation",(path,identity,device),device,
                    lambda:_create_conv(path,device),
                    estimated=sum(s for _,s,_ in identity)*2,workspace=GIB)


def _create_conv(path,device):
    import torch
    from asteroid.models import ConvTasNet
    folder=Path(path)
    cfg=vr.load_json(folder/"config.json")
    # Do not execute pickle objects or use remote from_pretrained loaders.
    checkpoint=torch.load(str(folder/"pytorch_model.bin"),map_location="cpu",weights_only=True)
    args=dict(checkpoint["model_args"])
    if checkpoint.get("model_name")!="ConvTasNet" or args.get("n_src")!=cfg["n_src"]:
        raise vr.VideoError("The local separator checkpoint and configuration disagree.")
    if checkpoint.get("task") not in ("sep_clean","sep_noisy"):
        raise vr.VideoError("Expected a speech-separation checkpoint.")
    # The installed Libri3Mix checkpoint has 8000 in serialized model_args,
    # but its companion configuration and upstream training recipe use 16000.
    reported_rate=args.get("sample_rate")
    args["sample_rate"]=cfg["sample_rate"]
    model=ConvTasNet(**args)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    details={"dataset":checkpoint.get("dataset"),"task":checkpoint.get("task"),
             "configured_sample_rate":cfg["sample_rate"],"checkpoint_sample_rate":reported_rate,
             "estimated_source_count":cfg["n_src"]}
    return model.to(device).eval(),details


def split_voices(pcm,rate,path):
    import numpy as np
    import torch
    identity=_identity([path/"pytorch_model.bin",path/"config.json"])
    cfg=vr.load_json(path/"config.json")
    target_rate=int(cfg["sample_rate"])
    mono=_resample(pcm.mean(axis=1),rate,target_rate)
    if not np.any(np.abs(mono)>1e-7):
        raise vr.VideoError("The mono speech-separation input is silent; stereo channels may cancel.")
    error=None
    for device in (["cuda","cpu"] if torch.cuda.is_available() else ["cpu"]):
        try:
            model,details=_load_conv(str(path),identity,device)
            with torch.inference_mode():
                # Use the upstream separation API. In particular its shared
                # amplitude normalization is necessary for older SI-SDR
                # checkpoints, whose raw forward scale is unconstrained.
                output=model.separate(torch.from_numpy(np.ascontiguousarray(mono))[None].to(device))
                stems=output[0].detach().float().cpu().numpy()
            if stems.shape!=(cfg["n_src"],len(mono)) or not np.isfinite(stems).all():
                raise vr.VideoError("Unexpected speech-separation output shape or values.")
            details={**details,"method":"Asteroid ConvTasNet","device":device,"model":path.name,
                     "normalization":"Asteroid separate (shared L1)"}
            if error:
                details["cuda_fallback"]=error
            return [(f"voice_candidate_{i+1}",v[:,None]) for i,v in enumerate(stems)],target_rate,mono[:,None],details
        except Exception as exc:
            if device=="cpu":
                raise
            error=str(exc)
            from model_runtime import POOL
            model=None
            POOL.discard("voice-separation","cuda")


def _load_uvr(path,identity):
    from model_runtime import POOL
    return POOL.get("vocal-separation",(path,identity),"cpu",lambda:_create_uvr(path),
                    estimated=sum(s for _,s,_ in identity)*3)


def _create_uvr(path):
    import sherpa_onnx as so
    cfg=so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
        uvr=so.OfflineSourceSeparationUvrModelConfig(model=path),
        num_threads=min(4,os.cpu_count() or 1),debug=False,provider="cpu"))
    if not cfg.validate():
        raise vr.VideoError("Invalid local UVR configuration.")
    return so.OfflineSourceSeparation(cfg)


def split_vocals(pcm,rate,path):
    import numpy as np
    if pcm.shape[1]>2:
        raise vr.VideoError("The local UVR backend supports mono/stereo audio, not multichannel surround.")
    # Upstream UVR examples use stereo PCM; retain original mono status.
    mono=pcm.shape[1]==1
    stereo=np.repeat(pcm,2,axis=1) if mono else pcm
    engine=_load_uvr(str(path),_identity([path]))
    result=engine.process(sample_rate=rate,samples=np.ascontiguousarray(stereo.T,dtype=np.float32))
    sample_rate=int(result.sample_rate)
    if len(result.stems)!=2 or sample_rate<=0:
        raise vr.VideoError("Unexpected UVR output.")
    reference=_resample(stereo,rate,sample_rate)
    stems=[]
    for label,stem in zip(("vocals_candidate","background_candidate"),result.stems):
        y=np.asarray(stem.data,dtype=np.float32).T
        if y.shape[1:]!=(2,) or not np.isfinite(y).all():
            raise vr.VideoError("Invalid UVR stem.")
        # A model may return a few padded samples; never silently invent
        # substantial missing content or shift the original source times.
        if abs(len(y)-len(reference))>max(2,round(.025*sample_rate)):
            raise vr.VideoError("UVR output duration differs materially from the input.")
        y=np.pad(y,((0,max(0,len(reference)-len(y))),(0,0)))[:len(reference)]
        stems.append((label,y.mean(axis=1,keepdims=True) if mono else y))
    if mono:
        reference=reference.mean(axis=1,keepdims=True)
    return stems,sample_rate,reference,{"method":"sherpa-onnx UVR","device":"cpu","model":path.name,
                "estimated_source_count":2,"note":"Non-vocals are one combined residual estimate, not separate music and effects."}


def _level(x):
    import numpy as np
    return {"rms_dbfs":round(20*math.log10(max(float(np.sqrt(np.mean(x*x))),1e-8)),3),
            "peak_dbfs":round(20*math.log10(max(float(np.abs(x).max()),1e-8)),3)}


def _plot(stems,rate,start,path):
    import numpy as np
    from scipy.signal import stft
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(stems),2,figsize=(11,2.6*len(stems)),squeeze=False)
    try:
        for row,(label,pcm) in enumerate(stems):
            # Use an actual channel instead of canceling opposite-phase
            # stereo signals. The original stem file retains every channel.
            ch=int(np.argmax(np.mean(pcm*pcm,axis=0)))
            y=pcm[:,ch]
            hop=max(1,math.ceil(len(y)/3000))
            n=len(y)//hop
            if n:
                blocks=y[:n*hop].reshape(n,hop)
                t=start+np.arange(n)*hop/rate
                axes[row,0].fill_between(t,blocks.min(1),blocks.max(1),linewidth=0)
            axes[row,0].set_ylim(-1,1)
            axes[row,0].set_ylabel(label.replace("_"," ")+"\nAmplitude")
            axes[row,0].set_title(f"Waveform (channel {ch+1})",fontsize=10)
            nperseg=min(1024,len(y))
            if nperseg>=8:
                f,t,z=stft(y,fs=rate,nperseg=nperseg,noverlap=3*nperseg//4,boundary=None,padded=False)
                axes[row,1].pcolormesh(start+t,f,20*np.log10(np.maximum(np.abs(z),1e-8)),
                                      shading="auto",vmin=-85,vmax=0)
            axes[row,1].set_ylim(0,rate/2)
            axes[row,1].set_ylabel("Hz")
            for ax in axes[row]:
                ax.set_xlim(start,start+len(y)/rate)
                ax.set_xlabel("Source time (s)")
        fig.tight_layout()
        tmp=path.with_name(path.stem+".tmp.png")
        fig.savefig(tmp,dpi=110)
        tmp.replace(path)
    finally:
        plt.close(fig)


def _speech_measurements(pcm,rate,start,end):
    """Reuse the existing VAD and pYIN engines on an estimated voice stem."""
    import numpy as np
    import librosa
    from adaptive_observation import _speech_activity
    y=_resample(pcm.mean(axis=1),rate,16000)
    rows=_speech_activity(y,start,end)
    report={"speech_activity":rows}
    if not rows or len(y)<2048:
        return report
    f0,voiced,prob=librosa.pyin(y,sr=16000,fmin=60,fmax=600,frame_length=2048,
                                hop_length=320,resolution=.2)
    t=start+np.arange(len(f0))*.02
    valid=np.isfinite(f0)&(t<end)
    voice_mask=np.zeros(len(t),dtype=bool)
    for r in rows:
        voice_mask|=(t>=r["start"])&(t<r["end"])
    valid&=voice_mask
    if valid.any():
        values=f0[valid]
        report.update(median_f0_hz=round(float(np.median(values)),2),
                      f0_p10_hz=round(float(np.percentile(values,10)),2),
                      f0_p90_hz=round(float(np.percentile(values,90)),2),
                      voiced_frames=int(valid.sum()),
                      pitch_trace=[[round(float(x),4),round(float(y),2),round(float(p),3)]
                                   for x,y,p in zip(t[valid],f0[valid],prob[valid])])
    return report


def separate_window(source,start,end,focus,cache_dir=None,cookiefile=None,
                    query=None,roi=None,anchor=None,reference=None):
    """Keep source intervals bounded, and separate only when the goal needs it."""
    import numpy as np
    import soundfile as sf
    import adaptive_observation as ao
    if focus not in FOCUSES:
        raise vr.VideoError("Unknown source-separation observation goal.")
    root=vr.cache_root(cache_dir)
    src,local,directory=vr.source_cache(source,root)
    meta=ao._metadata(src,local,directory,cookiefile,"audio")
    a,b=ao._scope(meta,start,end)
    if not 0<b-a<=30 or focus in ("overlap","separate") and b-a>12:
        raise vr.VideoError("Choose an audio source-separation window up to 30 seconds (12 for overlap or prompted separation).")
    prompted=focus=="separate"
    prompt_data=None
    visual_media=None
    visual_details=None
    if prompted:
        import sam_audio_backend as backend
        prompt_data=backend.prompt(src,directory,a,b,query,roi,anchor,reference)
        availability=backend.availability()
        if availability["status"]!="ready":
            return {"source":src,"start":a,"end":b,"focus":focus,
                    "status":"model_unavailable","stems":[],"backend":availability,
                    "warnings":["Optional SAM-Audio backend is not configured. No packages or weights were downloaded."]}
        model,text_model=backend.model_paths()
    _,clip,info=ao._clip(src,local,directory,a,b,cookiefile)
    timing=info["audio_timing"]
    if not timing["observed_native_samples"]:
        return {"source":src,"start":a,"end":info["end"],"focus":focus,
                "audio_clip":str(clip),"audio_timing":timing,
                "status":"no_decoded_audio_in_interval","stems":[],
                "warnings":["This interval contains no decoded audio; padding is not observed silence."]}
    if prompted and timing.get("missing_ranges"):
        return {"source":src,"start":a,"end":info["end"],"focus":focus,
                "audio_clip":str(clip),"audio_timing":timing,"status":"partial_audio","stems":[],
                "warnings":["Prompted separation requires observed audio throughout the requested interval."]}
    if not prompted:
        model=overlap_path() if focus=="overlap" else vocals_path()
    if model is None:
        return {"source":src,"start":a,"end":info["end"],"focus":focus,
                "audio_clip":str(clip),"status":"model_unavailable","stems":[],
                "warnings":["No compatible local speech-separation weights." if focus=="overlap"
                            else "No local sherpa-onnx UVR vocal/background model. The original audio remains available; no weights were downloaded."]}
    if prompted:
        paths=[model/"checkpoint.pt",model/"config.json",
               *(text_model/n for n in ("config.json","model.safetensors","spiece.model","tokenizer.json"))]
        family="prompted"
        video_identity=None
        if prompt_data["roi"] is not None or prompt_data["anchor"] is not None:
            from motion_evidence import _media
            from audio_clock import _signature
            visual_media=_media(src,local,directory,cookiefile)
            video_identity=_signature(visual_media)
        key=ao._key(["sam-audio-v1",a,b,_identity(paths),timing["media_identity"],
                    video_identity,prompt_data,_config().get("sam_audio_device","auto")])
    else:
        paths=[model/"pytorch_model.bin",model/"config.json"] if focus=="overlap" else [model]
        family="overlap" if focus=="overlap" else "vocals_background"
        key=ao._key(["source-separation-pts-v3",a,b,family,_identity(paths),timing["media_identity"]])
    folder=directory/"audio-sources"/key
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/"manifest.json"
    if manifest.is_file():
        try:
            result=vr.load_json(manifest)
            if result.get("schema")==2 and all(Path(s["path"]).is_file() for s in result["stems"]):
                vr.cache.touch_result(result)
                return _select(result,focus,folder)
        except (ValueError,OSError,KeyError,TypeError):
            pass
    pcm,rate=sf.read(str(clip),dtype="float32",always_2d=True)
    if not pcm.size or not np.isfinite(pcm).all():
        raise vr.VideoError("Invalid source samples.")
    if float(np.abs(pcm).max())<1e-4:
        return {"source":src,"start":a,"end":info["end"],"focus":focus,
                "audio_clip":str(clip),"audio_timing":timing,"status":"near_silent","stems":[],
                "warnings":[] if timing["complete"] else ["Only decoded samples are evidence of silence; the interval contains missing audio."]}
    if prompted:
        visual=None
        if visual_media is not None:
            visual,visual_details=backend._masked_video(visual_media,a,b,prompt_data)
        stems,sr,reference,details=backend.split(pcm,rate,model,text_model,prompt_data,visual)
        if visual_details:
            details["visual_evidence"]=visual_details
    else:
        stems,sr,reference,details=(split_voices(pcm,rate,model) if focus=="overlap" else split_vocals(pcm,rate,model))
    if not stems or any(len(y)==0 or not np.isfinite(y).all() for _,y in stems):
        raise vr.VideoError("Source separation returned invalid samples.")
    summed=np.sum([y for _,y in stems],axis=0)
    error=float(np.sqrt(np.mean((summed-reference)**2)))
    mixture_rms=float(np.sqrt(np.mean(reference**2)))
    peak=max(float(np.max(np.abs(y))) for _,y in stems)
    relative_error=error/max(mixture_rms,1e-8)
    if not math.isfinite(relative_error) or relative_error>1.0 or peak>10:
        return {"source":src,"start":a,"end":info["end"],"focus":focus,
                "audio_clip":str(clip),"status":"unreliable","stems":[],
                "model":details,"mixture_relative_rms_error":relative_error if math.isfinite(relative_error) else None,
                "warnings":["Separated estimates failed the gross output consistency check; inspect the original audio instead."]}
    gain=min(1.,.98/max(peak,1e-8))
    rows=[]
    for i,(label,y) in enumerate(stems,1):
        path=folder/f"stem-{i}.wav"
        tmp=folder/f"stem-{i}.tmp.wav"
        sf.write(str(tmp),y*gain,sr,subtype="PCM_16")
        tmp.replace(path)
        row={"label":label,"path":str(path),"start":a,"end":min(info["end"],a+len(y)/sr),
             "sample_rate":sr,"channels":y.shape[1],"sample_count":len(y),**_level(y)}
        rows.append(row)
    result={"source":src,"kind":"audio_sources","schema":2,"family":family,"start":a,"end":info["end"],
            "audio_clip":str(clip),"audio_timing":timing,"model":details,"stems":rows,
            "shared_pcm_gain":gain,"mixture_relative_rms_error":round(relative_error,6),
            "manifest":str(manifest),"status":"estimated",
            "note":"Estimated sources, not identified people or ground truth. Overlap output count is the checkpoint's fixed count. Music/noise, language and incorrect source count can degrade results. Reconstruction error does not measure separation accuracy. Raw mixture is preserved."}
    if prompted:
        result["prompt"]={k:v for k,v in prompt_data.items() if k!="track_samples"}
        result["note"]="Generative target and residual estimates, not original isolated tracks or proof that a visible object emitted a sound. Inspect the retained original mixture. Reconstruction error does not measure separation accuracy."
    vr.write_json(manifest,result)
    vr.cache.touch_result(result)
    return _select(result,focus,folder)


def _select(result,focus,folder):
    import soundfile as sf
    import numpy as np
    # Separation naturally creates multiple stems, but subsequent processing
    # must respect the observation goal. Cache additional evidence on demand.
    out=dict(result)
    out["focus"]=focus
    if focus=="vocals":
        out["stems"]=[s for s in result["stems"] if s["label"]=="vocals_candidate"]
    elif focus=="background":
        out["stems"]=[s for s in result["stems"] if s["label"]=="background_candidate"]
    warnings=[] if result.get("audio_timing",{}).get("complete") else [
        "Audio timing has gaps or is unverified; estimated stems are not evidence inside missing intervals."]
    plot=folder/("sources.png" if focus in ("overlap","separate") else f"{focus}.png")
    selected=[]
    changed=False
    for row in out["stems"]:
        need_voice=focus!="separate" and row["label"]!="background_candidate" and row["peak_dbfs"]>-55
        if not plot.is_file() or need_voice and "speech_activity" not in row:
            pcm,rate=sf.read(row["path"],dtype="float32",always_2d=True)
            if not plot.is_file():
                selected.append((row["label"],pcm))
            if need_voice and "speech_activity" not in row:
                try:
                    row.update(_speech_measurements(pcm,rate,row["start"],row["end"]))
                    changed=True
                except Exception as exc:
                    warnings.append(f"{row['label']} speech features unavailable: {exc}")
    if selected:
        _plot(selected,out["stems"][0]["sample_rate"],out["start"],plot)
    if changed:
        vr.write_json(Path(result["manifest"]),result)
    out["preview"]=str(plot)
    out["warnings"]=warnings
    vr.cache.touch_result(out)
    return out
