"""Word-aligned acoustic evidence for a selected voice or mixed-audio excerpt."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import tempfile

import video_reader as vr
import cache_policy as cache


def stem_context(source,root):
    """Recognize only validated, reader-generated separated audio assets."""
    p=Path(source).expanduser()
    if not p.is_absolute():
        return None
    p=p.absolute()
    try:
        parts=p.relative_to(root).parts
    except ValueError:
        return None
    if len(parts)!=4 or parts[1]!="audio-sources" or p.name not in ("stem-1.wav","stem-2.wav","stem-3.wav"):
        return None
    directory=root/parts[0]
    manifest=p.parent/"manifest.json"
    owner=cache.owner(directory)
    if not owner or not cache.classify(parts[1:]) or not cache._safe_chain(root,p) or not cache._safe_chain(root,manifest):
        raise vr.VideoError("Unrecognized or expired separated audio asset.")
    data=vr.load_json(manifest)
    if data.get("kind")!="audio_sources" or data.get("schema")!=2 or data.get("status")!="estimated":
        raise vr.VideoError("The separated audio asset has no current validated manifest.")
    for row in data.get("stems",[]):
        if Path(row.get("path",""))==p:
            return {"path":p,"source":owner["source"],"start":float(row["start"]),
                    "end":float(row["end"]),"label":row["label"],"parent_manifest":str(manifest),
                    "audio_timing":data.get("audio_timing")}
    raise vr.VideoError("Audio stem is not listed in the separation manifest.")


def _db(x):
    import numpy as np
    return round(20*math.log10(max(float(np.sqrt(np.mean(x*x))),1e-8)),2) if len(x) else None


def _acoustics(pcm,rate,start,end,rows):
    """Reuse library pitch and VAD; align numerical measurements with ASR words."""
    import numpy as np
    import librosa
    from audio_sources import _resample
    from adaptive_observation import _speech_activity
    # Inspect the strongest actual channel, not a phase-cancelled downmix.
    ch=int(np.argmax(np.mean(pcm*pcm,axis=0)))
    y=_resample(pcm[:,ch],rate,16000)
    hop=320
    activity=_speech_activity(y,start,end)
    speech_time=sum(r["end"]-r["start"] for r in activity)
    gaps=[{"start":p["end"],"end":q["start"],"duration":round(q["start"]-p["end"],4)}
          for p,q in zip(activity,activity[1:]) if q["start"]>p["end"]]
    # pYIN requires a sufficiently long frame. Keep timing/energy even if
    # reliable pitch estimation is not available.
    f0=np.empty(0)
    t=np.empty(0)
    probs=np.empty(0)
    if len(y)>=2048:
        f0,voiced,probs=librosa.pyin(y,sr=16000,fmin=60,fmax=600,frame_length=2048,
                                     hop_length=hop,resolution=.2)
        t=start+np.arange(len(f0))*hop/16000
    speech_mask=np.zeros(len(t),dtype=bool)
    for r in activity:
        speech_mask|=(t>=r["start"])&(t<r["end"])
    valid=np.isfinite(f0)&speech_mask&(probs>=.5)
    baseline=float(np.median(f0[valid])) if valid.any() else None
    # Use the observed speech-only level as reference for relative prominence.
    speech_samples=[pcm[max(0,round((r["start"]-start)*rate)):min(len(pcm),round((r["end"]-start)*rate)),ch]
                    for r in activity]
    ref=_db(np.concatenate(speech_samples)) if speech_samples else None
    words=[]
    prev_end=None
    for segment in rows:
        for word in segment.get("words",[]):
            a,b=word["start"],word["end"]
            i,j=max(0,round((a-start)*rate)),min(len(pcm),round((b-start)*rate))
            level=_db(pcm[i:j,ch])
            mask=valid&(t>=a)&(t<b)
            pitch=float(np.median(f0[mask])) if mask.any() else None
            words.append({"text":word["text"],"start":a,"end":b,"duration":round(b-a,4),
                "asr_probability":word.get("probability"),"rms_dbfs":level,
                "relative_level_db":round(level-ref,2) if level is not None and ref is not None else None,
                "median_f0_hz":round(pitch,2) if pitch is not None else None,
                "pitch_offset_semitones":round(12*math.log2(pitch/baseline),2) if pitch and baseline else None,
                "voiced_frames":int(mask.sum()),"gap_before_seconds":round(max(0,a-prev_end),4) if prev_end is not None else None})
            prev_end=max(b,prev_end or b)
    trace=[[round(float(tm),6),round(float(f),2) if ok else None,round(float(p),3) if math.isfinite(float(p)) else None]
           for tm,f,p,ok in zip(t,f0,probs,valid) if tm<end]
    return {"method":"Silero VAD + librosa pYIN + word-aligned PCM RMS",
            "measured_channel":ch+1,"speech_activity":activity,"speech_seconds":round(speech_time,4),
            "pause_intervals":gaps,"median_f0_hz":round(baseline,2) if baseline else None,
            "speech_reference_rms_dbfs":ref,"asr_token_count":len(words),
            "asr_tokens_per_speech_second":round(len(words)/speech_time,3) if speech_time>0 and words else None,
            "words":words,"pitch_trace_columns":["time","f0_hz","voiced_probability"],"pitch_trace":trace}


def analyze(path,source,origin,limit,start,end,focus,language,stem=None,audio_timing=None):
    import numpy as np
    import soundfile as sf
    import adaptive_observation as ao
    path=Path(path)
    a=origin if start is None else float(start)
    b=limit if end is None else float(end)
    if not (math.isfinite(a) and math.isfinite(b) and origin<=a<b<=limit+1e-6 and b-a<=30):
        raise vr.VideoError("Choose an interval within the audio asset, at most 30 seconds; times use the original source clock.")
    # The cached WAV is short and read-only. Slicing creates no persistent copy.
    with sf.SoundFile(str(path)) as audio:
        rate=audio.samplerate
        i=max(0,math.ceil((a-origin)*rate-1e-7))
        j=min(len(audio),math.floor((b-origin)*rate+1e-7))
        audio.seek(i)
        pcm=audio.read(j-i,dtype="float32",always_2d=True) if j>i else None
    if pcm is None or not pcm.size or not np.isfinite(pcm).all():
        raise vr.VideoError("No valid samples inside the requested interval.")
    a,b=origin+i/rate,origin+j/rate
    # Hash exactly the observed samples, so replacing a cached stem cannot
    # silently reuse recognition from a different waveform.
    digest=hashlib.sha256(pcm.tobytes()).hexdigest()
    try:
        engine,model=vr.select_model()
        model_id=[engine,model]
        model_path=Path(model)
        weights=model_path/"model.bin" if model_path.is_dir() else model_path
        if weights.is_file():
            st=weights.stat()
            model_id.extend([st.st_size,st.st_mtime_ns])
    except Exception:
        model_id=[vr.configured_model()]
    key=ao._key(["voice-detail-pts-v2",path.name,a,b,digest,focus,language,model_id,
                 (audio_timing or {}).get("timestamp_basis")])
    artifact=path.parent/f"voice-detail-{key}.json"
    if artifact.is_file():
        try:
            cached=vr.load_json(artifact)
            if cached.get("kind")=="voice_detail" and not cached.get("warnings"):
                cache.touch_result(cached)
                return _compact(cached)
        except (OSError,ValueError):
            pass
    result={"source":source,"kind":"voice_detail","focus":focus,"start":a,"end":b,
            "audio_clip":str(path),"audio_clip_source_start":origin,"source_stem":stem["label"] if stem else None,
            "estimated_source":bool(stem),"parent_manifest":stem["parent_manifest"] if stem else None,
            "sample_rate":rate,"channels":pcm.shape[1],"sample_count":len(pcm),
            "speech":[],"warnings":[],"manifest":str(artifact)}
    if audio_timing:
        result["audio_timing"]=audio_timing
        if not audio_timing.get("complete"):
            result["warnings"].append("Audio contains missing or discontinuous timestamp ranges; padding is not observed silence.")
    else:
        result["warnings"].append("Legacy audio asset: sample-to-source timing has not been validated against PTS.")
    has_observed=audio_timing is None or any(x<b and y>a for x,y in audio_timing.get("observed_ranges",[]))
    if not has_observed:
        result["status"]="no_decoded_audio_in_interval"
    elif float(np.abs(pcm).max())<1e-4:
        result["status"]="near_silent"
    else:
        result["status"]="measured"
        try:
            with tempfile.TemporaryDirectory(prefix="video-reader-voice-") as tmp:
                wav=Path(tmp)/"excerpt.wav"
                sf.write(str(wav),pcm,rate,subtype="PCM_16")
                segments,details=vr.transcribe(wav,language=language,word_timestamps=True)
            for row in segments:
                lo=max(a,a+float(row["start"]))
                hi=min(b,a+float(row["end"]))
                if hi<=lo:
                    continue
                words=[]
                for word in row.get("words",[]):
                    if word.get("start") is None or word.get("end") is None:
                        continue
                    w0=max(lo,a+float(word["start"]))
                    w1=min(hi,a+float(word["end"]))
                    if w1>w0:
                        words.append({**word,"start":round(w0,6),"end":round(w1,6)})
                result["speech"].append({**row,"start":round(lo,6),"end":round(hi,6),"words":words})
            result["recognition"]=details
        except Exception as exc:
            result["warnings"].append("Speech recognition unavailable: "+str(exc))
        if focus=="prosody":
            try:
                result["prosody"]=_acoustics(pcm,rate,a,b,result["speech"])
            except Exception as exc:
                result["warnings"].append("Acoustic analysis unavailable: "+str(exc))
    result["note"]="Word timings are ASR estimates. Relative pitch, level and duration are acoustic evidence, not a semantic stress or emotion classifier. ASR token rate is not a language-independent word rate. Estimated stems may contain leakage."
    vr.write_json(artifact,result)
    cache.touch_result(result)
    return _compact(result)


def _compact(result):
    out=dict(result)
    if "prosody" in out:
        out["prosody"]={k:v for k,v in out["prosody"].items() if k!="pitch_trace"}
        out["prosody"]["pitch_trace_rows"]=len(result["prosody"]["pitch_trace"])
    return out


def observe_stem(stem,start,end,focus,language):
    if focus not in ("auto","speech","prosody"):
        raise vr.VideoError("For a selected voice stem use speech or prosody; listen_clip opens the waveform.")
    return analyze(stem["path"],stem["source"],stem["start"],stem["end"],start,end,
                   "speech" if focus=="auto" else focus,language,stem,stem.get("audio_timing"))


def observe_mix(source,local,directory,start,end,language,cookiefile):
    import adaptive_observation as ao
    _,path,info=ao._clip(source,local,directory,start,end,cookiefile)
    return analyze(path,source,start,info["end"],start,info["end"],"prosody",language,
                   audio_timing=info["audio_timing"])
