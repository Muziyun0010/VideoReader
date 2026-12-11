"""Read synchronized, low-level media evidence without a captioning LLM."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import video_reader as vr
import media_evidence as me

SR = 16000


def overlaps(rows, a, b):
    return [r for r in rows if r["end"] > a and r["start"] < b]


def tagger_paths():
    base = Path(__file__).resolve().parent / "models" / "audio-tagging"
    return (Path(os.environ.get("VIDEO_READER_AUDIO_TAGGER", str(base / "model.int8.onnx"))).expanduser(),
            Path(os.environ.get("VIDEO_READER_AUDIO_LABELS", str(base / "class_labels_indices.csv"))).expanduser())


def audio_tagger():
    model, labels = tagger_paths()
    if not (model.is_file() and labels.is_file()):
        return None
    import sherpa_onnx as so
    config = so.AudioTaggingConfig(
        model=so.AudioTaggingModelConfig(ced=str(model), num_threads=2, provider="cpu"),
        labels=str(labels), top_k=8)
    if not config.validate():
        raise vr.VideoError("Invalid local CED audio-tagging model.")
    from model_runtime import POOL,file_identity
    identity=file_identity(model,labels)
    return POOL.get("audio-tagger",identity,"cpu",lambda:so.AudioTagging(config),
                    estimated=sum(s for _,s,_ in identity)*3)


def audio_events(tagger, y, start, end, a, b):
    import numpy as np
    # AudioSet classifiers are clip-level classifiers, not precise event localizers.
    center = (a + b) / 2
    lo, hi = max(start, min(center - 2.5, end - 5)), min(end, max(center + 2.5, start + 5))
    samples = np.ascontiguousarray(y[round((lo-start)*SR):round((hi-start)*SR)], dtype=np.float32)
    if len(samples) < SR // 2:
        return []
    stream = tagger.create_stream()
    stream.accept_waveform(SR, samples)
    events = tagger.compute(stream)
    return {"context_start": round(lo,3), "context_end": round(hi,3),
            "candidates": [{"label": r.name, "score": round(float(r.prob),4)} for r in events]}


def native_clip(source, start, end, folder):
    from audio_clock import render_clip
    return render_clip(source,start,end,folder)[0]


def contact_sheet(frames, path):
    from PIL import Image, ImageOps, ImageDraw
    if not frames:
        return None
    cols = min(3, len(frames))
    rows = math.ceil(len(frames)/cols)
    cw, ch = 400, 300
    sheet = Image.new("RGB", (cols*cw, rows*ch), "#111111")
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(frames):
        x,y = i%cols*cw, i//cols*ch
        with Image.open(frame["path"]) as im:
            thumb = ImageOps.contain(im.convert("RGB"), (cw-8,ch-28))
            sheet.paste(thumb, (x+(cw-thumb.width)//2,y+24))
        actual = frame.get("actual_time")
        label = vr.timestamp(actual) if actual is not None else "~" + vr.timestamp(frame["time"])
        draw.text((x+8,y+5), label, fill="white")
    sheet.save(path, quality=90)
    return str(path)


def acoustic_trace(y, start, folder, activity):
    import numpy as np
    import librosa
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    hop = 320
    # Use library implementations rather than hand-written pitch / spectral algorithms.
    f0, voiced, probability = librosa.pyin(y, sr=SR, fmin=60, fmax=600, frame_length=2048,
                                            hop_length=hop, resolution=.2)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=hop,
                                         n_mels=80, fmax=8000)
    times = start + librosa.frames_to_time(np.arange(len(f0)),sr=SR,hop_length=hop)
    speech = [{"start":round(start+x["start"]/SR,3),"end":round(start+x["end"]/SR,3)}
              for x in get_speech_timestamps(y, VadOptions(min_speech_duration_ms=100,
                  min_silence_duration_ms=180, speech_pad_ms=30), sampling_rate=SR)]
    trace = [{"time":round(float(t),3), "f0_hz":round(float(p),2) if np.isfinite(p) else None,
              "voiced":bool(v), "voiced_probability":round(float(c),3),
              "rms_dbfs":round(float(20*np.log10(max(float(r),1e-8))),2)}
             for t,p,v,c,r in zip(times,f0,voiced,probability,rms)]
    trace_path=folder/"acoustic_trace.json"
    vr.write_json(trace_path,trace)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    end = start+len(y)/SR
    fig,axes=plt.subplots(4,1,figsize=(12,6.6),sharex=True,
                          gridspec_kw={"height_ratios":[1,2,1.5,.8]})
    ax=axes[0]
    # Envelope at display resolution. Keep actual waveform data in the WAV.
    stride=max(1,len(y)//12000)
    t=start+np.arange(0,len(y),stride)/SR
    ax.plot(t,y[::stride],lw=.45)
    ax.set_ylabel("Waveform")
    axes[1].imshow(librosa.power_to_db(mel,ref=np.max),origin="lower",aspect="auto",
                   extent=(start,end,0,80),vmin=-70,vmax=0,cmap="magma")
    axes[1].set_ylabel("Mel band")
    axes[2].scatter(times[np.isfinite(f0)],f0[np.isfinite(f0)],s=2)
    axes[2].set_ylim(55,620)
    axes[2].set_ylabel("F0 (Hz)")
    for r in speech:
        axes[3].axvspan(r["start"],r["end"],ymin=.7,ymax=.96,color="#777777")
    labels=sorted({r["speaker"] for r in activity if r.get("speaker")})
    palette=plt.get_cmap("tab10")
    for i,name in enumerate(labels):
        for r in activity:
            if r.get("speaker")==name:
                axes[3].axvspan(max(start,r["start"]),min(end,r["end"]),
                                ymin=.6*i/max(1,len(labels)),ymax=.6*(i+1)/max(1,len(labels)),
                                color=palette(i%10),alpha=.8)
    axes[3].set_yticks([])
    axes[3].set_ylabel("Speech")
    axes[3].set_xlabel("Source time (seconds)")
    axes[3].set_xlim(start,end)
    for ax in axes:
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("Audio evidence: mono analysis; pitch estimates may include music or overlapping voices")
    fig.tight_layout()
    plot=folder/"acoustic.png"
    fig.savefig(plot,dpi=130)
    plt.close(fig)
    return trace,speech,str(trace_path),str(plot)


def sense(source,start=0,end=12,step=2,cache_dir=None,segments_path=None,activity_path=None,
          include_frames=True,include_audio=True,words=False,language=None,events=True,cookiefile=None):
    import numpy as np
    if not(0<=start<end and end-start<=30 and .25<=step<=15 and math.ceil((end-start)/step)<=24):
        raise vr.VideoError("Choose at most 30 seconds and 24 windows; interval >= .25 seconds.")
    if not (include_frames or include_audio):
        raise vr.VideoError("Select at least one media modality.")
    if words and not include_audio:
        raise vr.VideoError("Word timing requires audio.")
    src,local,directory=vr.source_cache(source,vr.cache_root(cache_dir))
    meta=vr.metadata(src,local,directory,cookiefile)
    duration=meta.get("duration")
    if duration is not None:
        end=min(end,float(duration))
    if end<=start:
        raise vr.VideoError("Requested window is outside media duration.")
    # Keep all evidence on the original source time axis.
    token=hashlib.sha256(json.dumps([start,end,step,include_frames,include_audio,"pts-audio-v1"]).encode()).hexdigest()[:16]
    folder=directory/"sense"/token
    folder.mkdir(parents=True,exist_ok=True)
    activity=overlaps(activity_path if isinstance(activity_path,list) else vr.load_json(Path(activity_path)),start,end) if activity_path and include_audio else []
    rows=overlaps(vr.load_json(Path(segments_path)),start,end) if segments_path and include_audio else []
    trace,speech=[],[]
    result={"source":src,"title":meta.get("title"),"start":start,"end":end,"warnings":[]}
    tagger=None
    if include_audio:
        from adaptive_observation import _clip
        _,clip,clip_info=_clip(src,local,directory,start,end,cookiefile)
        result["audio_timing"]=clip_info["audio_timing"]
        if not result["audio_timing"]["complete"]:
            result["warnings"].append("Audio contains timestamp gaps or discontinuities; padding is not observed silence.")
        y=me.decode(clip)
        end=min(end,start+len(y)/SR)
        result.update(audio_clip=str(clip),audio_analysis_sample_rate=SR,end=end)
        if words and result["audio_timing"]["observed_native_samples"]:
            settings=[language,vr.configured_model(),start,end,"words-v1"]
            key=hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:16]
            word_path=folder/("words-"+key+".json")
            if word_path.is_file():
                rows=vr.load_json(word_path)
            else:
                rows,detail=vr.transcribe(clip,language=language,word_timestamps=True)
                for row in rows:
                    row["start"]+=start
                    row["end"]+=start
                    for w in row.get("words",[]):
                        w["start"]+=start
                        w["end"]+=start
                vr.write_json(word_path,rows)
            result["word_segments"]=str(word_path)
            result["speech_timestamp_basis"]="decoded_audio_pts_grid"
            if activity:
                rows=me.align_segments(rows,activity)
        if result["audio_timing"]["observed_native_samples"]:
            try:
                trace,speech,trace_path,plot=acoustic_trace(y,start,folder,activity)
                result.update(acoustic_trace=trace_path,acoustic_plot=plot)
            except Exception as exc:
                result["warnings"].append("Acoustic feature extraction unavailable: "+str(exc))
        if events and result["audio_timing"]["observed_native_samples"]:
            try:
                tagger=audio_tagger()
                if tagger is None:
                    result["warnings"].append("No local audio event weights configured.")
            except Exception as exc:
                result["warnings"].append("Audio event model unavailable: "+str(exc))
    windows=[(float(a),float(min(a+step,end))) for a in np.arange(start,end,step) if a<end]
    frames=vr.extract_frames(src,[(a+b)/2 for a,b in windows],cache_dir,
                             cookiefile=cookiefile,max_width=720) if include_frames else [None]*len(windows)
    if include_frames:
        result["contact_sheet"]=contact_sheet(frames,folder/"frames.jpg")
        if include_audio:
            from audio_clock import describe_source
            result["audio_video_clock"]=describe_source(src,local,directory)
    records=[]
    for (a,b),frame in zip(windows,frames):
        record={"start":round(a,3),"end":round(b,3),"frame":frame,
                "transcript":overlaps(rows,a,b),"speaker_activity":overlaps(activity,a,b),
                "speech_activity":overlaps(speech,a,b)}
        if include_audio and result["audio_timing"]["observed_native_samples"]:
            samples=y[round((a-start)*SR):round((b-start)*SR)]
            subset=[r for r in trace if a<=r["time"]<b and r["f0_hz"] is not None]
            rms=float(np.sqrt(np.mean(samples**2))) if samples.size else 0
            record["acoustic"]={"rms_dbfs":round(20*math.log10(max(rms,1e-8)),2),
                "voiced_f0_median_hz":round(float(np.median([r["f0_hz"] for r in subset])),2) if subset else None}
            if tagger is not None:
                try:
                    record["audio_events"]=audio_events(tagger,y,start,end,a,b)
                except Exception as exc:
                    result["warnings"].append("Audio event inference unavailable: "+str(exc))
                    tagger=None
        records.append(record)
    result.update(windows=records, note="Time-aligned measurements and classifier hypotheses, not a narrative. No inference of identity, emotion, intent or audiovisual causality.")
    manifest=folder/"sense.json"
    result["manifest"]=str(manifest)
    vr.write_json(manifest,result)
    vr.cache.touch_result(result)
    return result
