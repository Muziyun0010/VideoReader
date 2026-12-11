"""Local audio diarization and timestamp-aligned audiovisual evidence.

Acoustic clustering is an explicitly experimental, model-free fallback.
It uses speech activity and acoustic features, never words or video colors.
An already-installed local pyannote pipeline can be supplied for stronger diarization.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import video_reader as vr

SR = 16000
STEP = 0.5
WINDOW = 2.0
VERSION = "audio-diar-pts-v2"


def decode(media):
    import numpy as np
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise vr.VideoError("FFmpeg is required for audio analysis.")
    raw = subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-i", str(media),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"], timeout=300)
    y = np.frombuffer(raw, dtype="<f4").copy()
    if not y.size:
        raise vr.VideoError("No decodable audio stream.")
    return y


def acoustic_features(y):
    import numpy as np
    from scipy.fft import rfft, irfft, dct

    hop, size, nfft = 160, 640, 2048
    padded = np.pad(y, (size // 2, size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    frequencies = np.fft.rfftfreq(nfft, 1 / SR)
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    bands = hz(np.linspace(mel(70), mel(7600), 42))
    bank = np.maximum(0, np.minimum(
        (frequencies[None, :] - bands[:-2, None]) / (bands[1:-1] - bands[:-2])[:, None],
        (bands[2:, None] - frequencies[None, :]) / (bands[2:] - bands[1:-1])[:, None]))
    bank = bank.astype(np.float32)
    win = np.hanning(size).astype(np.float32)
    feats, energies, pitches, harmonics = [], [], [], []
    for start in range(0, len(frames), 2048):
        raw = np.asarray(frames[start:start+2048], dtype=np.float32)
        raw = raw - raw.mean(axis=1, keepdims=True)
        spec = rfft(raw * win, n=nfft, axis=1)
        power = np.abs(spec) ** 2
        mfcc = dct(np.log(np.maximum(power @ bank.T, 1e-9)), type=2, norm="ortho", axis=1)[:, 1:17]
        ac = irfft(power, n=nfft, axis=1)
        # Relative autocorrelation peak estimates fundamental frequency.
        ac /= np.maximum(ac[:, :1], 1e-9)
        peaks = ac[:, 36:267]
        best = peaks.argmax(axis=1)
        strength = peaks[np.arange(len(best)), best]
        # Prefer the first comparable local peak to reduce octave errors.
        local = (peaks[:, 1:-1] > peaks[:, :-2]) & (peaks[:, 1:-1] >= peaks[:, 2:])
        eligible = local & (peaks[:, 1:-1] >= np.maximum(0.34, strength[:, None] * 0.88))
        first = eligible.argmax(axis=1) + 1
        best = np.where(eligible.any(axis=1), first, best)
        strength = peaks[np.arange(len(best)), best]
        pitch = np.where(strength >= 0.34, np.log(SR / (best + 36)), np.nan)
        feats.append(mfcc)
        pitches.append(pitch)
        harmonics.append(strength)
        energies.append(np.sqrt(np.mean(raw**2, axis=1)))
    return (np.arange(len(frames)) * hop / SR, np.concatenate(feats), np.concatenate(energies),
            np.concatenate(pitches), np.concatenate(harmonics))


def acoustic_diarize(y, speakers=None):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if len(y) > SR * 60 * 45:
        raise vr.VideoError("Experimental acoustic diarization supports up to 45 minutes per recording.")
    speech = get_speech_timestamps(y, VadOptions(min_speech_duration_ms=150,
        min_silence_duration_ms=230, speech_pad_ms=60), sampling_rate=SR)
    intervals = [(s["start"]/SR, s["end"]/SR) for s in speech]
    if not intervals:
        return [], {"method": "acoustic-clustering", "speech_intervals": 0, "speaker_count": 0}
    t, mfcc, rms, pitch, harmonics = acoustic_features(y)
    mask = np.zeros(len(t), dtype=bool)
    for a,b in intervals:
        mask[int(a*100):min(len(t), math.ceil(b*100))] = True
    threshold = max(float(np.quantile(rms[mask], .2)), 1e-5)
    active = mask & (rms >= threshold)
    cells, features = [], []
    duration = len(y)/SR
    for a in np.arange(0, duration, STEP):
        b = min(a+STEP, duration)
        voiced = sum(max(0, min(b,e)-max(a,s)) for s,e in intervals)
        if voiced < min(.13,(b-a)*.45):
            continue
        center = (a+b)/2
        lo, hi = max(0,int((center-WINDOW/2)*100)), min(len(t),math.ceil((center+WINDOW/2)*100))
        ix = np.flatnonzero(active[lo:hi])+lo
        if len(ix) < 12:
            continue
        v = mfcc[ix]
        p = pitch[ix]
        valid = p[np.isfinite(p)]
        # Pitch missingness is kept separate from the estimate itself.
        f0 = np.quantile(valid, [.25,.5,.75]) if len(valid) >= 5 else [np.nan]*3
        feat = np.r_[np.median(v,axis=0), np.std(v,axis=0), f0, len(valid)/len(ix),
                     np.mean(harmonics[ix])]
        features.append(feat)
        cells.append((float(a),float(b),float(voiced)))
    if not cells:
        return [], {"method":"acoustic-clustering","speaker_count":0,"speech_intervals":len(intervals)}
    X = np.asarray(features)
    for j in range(X.shape[1]):
        good = np.isfinite(X[:,j])
        X[~good,j] = np.median(X[good,j]) if good.any() else 0
    X = np.clip(StandardScaler().fit_transform(X), -4,4)
    X[:,16:32] *= .55
    X[:,32:35] *= 1.7
    X[:,35:] *= .6
    k = speakers
    scores = {}
    if k is not None and not 1 <= k <= min(10,len(X)):
        raise vr.VideoError("Requested number of speakers is out of range for this recording.")
    if k is None:
        for n in range(2,min(6,len(X)-1)+1):
            km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(X)
            counts = np.bincount(km.labels_,minlength=n)
            if counts.min() < max(3,len(X)*.035):
                continue
            scores[n] = float(silhouette_score(X,km.labels_,sample_size=min(2000,len(X)),random_state=0))
        k = max(scores,key=lambda n:scores[n]-.045*(n-2)) if scores else 1
        if k > 1 and scores[k] < .20:
            k = 1
    km = KMeans(n_clusters=k, n_init=15, random_state=0).fit(X)
    distances = km.transform(X)**2
    scale = max(float(np.median(np.min(distances,axis=1))), 1)
    costs = distances / scale
    # Continuity penalty, relaxed at speech gaps. No text/visual input.
    back = np.zeros((len(X),k),dtype=int)
    dp = costs[0].copy()
    for i in range(1,len(X)):
        gap = cells[i][0]-cells[i-1][1]
        penalty = 0.04 if gap > .24 else .36
        edges = dp[:,None] + penalty*(1-np.eye(k))
        back[i] = edges.argmin(axis=0)
        dp = edges.min(axis=0)+costs[i]
    labels = np.zeros(len(X),dtype=int)
    labels[-1] = dp.argmin()
    for i in range(len(X)-1,0,-1):
        labels[i-1] = back[i,labels[i]]
    names = {}
    turns = []
    for i,((a,b,voiced),label) in enumerate(zip(cells,labels)):
        label = int(label)
        if label not in names:
            names[label] = "SPEAKER_%02d" % (len(names)+1)
        speaker = names[label]
        d = distances[i]
        other = min((d[j] for j in range(k) if j != label),default=d[label])
        margin = float((other-d[label])/max(other,d[label],1e-6)) if k>1 else None
        # Trim cells to actual speech; preserve pauses and confidence evidence.
        for s,e in intervals:
            if e<=a:
                continue
            if s>=b:
                break
            lo,hi = max(a,s),min(b,e)
            if hi-lo<.03:
                continue
            if turns and turns[-1]["speaker"]==speaker and lo-turns[-1]["end"]<=.18:
                prior=turns[-1]
                if margin is not None:
                    n=prior.pop("_n",1)
                    prior["acoustic_margin"] = (prior["acoustic_margin"]*n+margin)/(n+1)
                    prior["_n"]=n+1
                prior["end"]=round(hi,3)
            else:
                turns.append({"start":round(lo,3),"end":round(hi,3),"speaker":speaker,"acoustic_margin":margin,"_n":1})
    for row in turns:
        row.pop("_n",None)
    return turns, {"method":"acoustic-clustering","speaker_count":len(names),
        "requested_speakers":speakers,"speech_intervals":len(intervals),
        "estimated_count_scores":scores,"overlap_supported":False,
        "note":"Experimental acoustic grouping; margins are not calibrated probabilities."}


def pyannote_diarize(y, pipeline_path, speakers=None, device="auto"):
    # A local pipeline must also have all of its component weights installed.
    p = Path(pipeline_path).expanduser().resolve()
    if p.is_dir():
        p = p/"config.yaml"
    if not p.is_file():
        raise vr.VideoError("Provide an existing local pyannote pipeline config.")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    from pyannote.audio import Pipeline
    model = Pipeline.from_pretrained(str(p))
    target = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    model.to(torch.device(target))
    kwargs = {"num_speakers":speakers} if speakers else {}
    result = model({"waveform":torch.from_numpy(y).unsqueeze(0),"sample_rate":SR},**kwargs)
    annotation = getattr(result,"speaker_diarization",result)
    labels, turns = {}, []
    for segment,_,label in annotation.itertracks(yield_label=True):
        if label not in labels:
            labels[label]="SPEAKER_%02d" % (len(labels)+1)
        turns.append({"start":round(segment.start,3),"end":round(segment.end,3),"speaker":labels[label]})
    return turns,{"method":"pyannote-local","speaker_count":len(labels),
        "overlap_supported":True,"device":target}


def sherpa_paths():
    base=Path(__file__).resolve().parent/"models"/"diarization"
    return (Path(os.environ.get("VIDEO_READER_SPEAKER_SEGMENTATION",str(base/"segmentation.onnx"))).expanduser(),
            Path(os.environ.get("VIDEO_READER_SPEAKER_EMBEDDING",str(base/"embedding.onnx"))).expanduser())


def _sherpa_diarize_native(y, segmentation, embedding, speakers=None):
    import numpy as np
    import sherpa_onnx as so
    if speakers is not None and not 1<=speakers<=50:
        raise vr.VideoError("Invalid requested speaker count.")
    config=so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=4),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(embedding),num_threads=4),
        clustering=so.FastClusteringConfig(num_clusters=speakers or -1,threshold=.5),
        min_duration_on=.25,min_duration_off=.35)
    if not config.validate():
        raise vr.VideoError("Invalid local sherpa-onnx diarization models.")
    # This native call runs in the isolated recording worker below.
    sd=so.OfflineSpeakerDiarization(config)
    if sd.sample_rate!=SR:
        raise vr.VideoError("Unexpected diarization sample rate.")
    rows=sd.process(np.ascontiguousarray(y,dtype=np.float32)).sort_by_start_time()
    names={}
    turns=[]
    for row in rows:
        if row.speaker not in names:
            names[row.speaker]="SPEAKER_%02d"%(len(names)+1)
        turns.append({"start":round(row.start,3),"end":round(row.end,3),"speaker":names[row.speaker]})
    return turns,{"method":"sherpa-onnx","speaker_count":len(names),"requested_speakers":speakers,
                  "overlap_supported":True,"device":"cpu","segmentation_model":str(segmentation),
                  "embedding_model":str(embedding)}


def sherpa_diarize(y,segmentation,embedding,speakers=None):
    """Isolate native crashes; retain a trained embedding-based fallback."""
    import tempfile
    import numpy as np
    if speakers is not None and not 1<=speakers<=50:
        raise vr.VideoError("Invalid requested speaker count.")
    if not len(y):
        return [],{"method":"empty_audio","speaker_count":0,"requested_speakers":speakers}
    if float(np.max(np.abs(y)))<1e-4:
        return [],{"method":"near_silent_audio","speaker_count":0,"requested_speakers":speakers}
    with tempfile.TemporaryDirectory(prefix="video-reader-diarization-") as td:
        folder=Path(td)
        samples=folder/"samples.npy"
        np.save(samples,np.ascontiguousarray(y,dtype=np.float32),allow_pickle=False)
        result=folder/"result.json"
        command=[sys.executable,str(Path(__file__).resolve().with_name("diarization_worker.py")),
                 str(samples),str(Path(segmentation).resolve()),str(Path(embedding).resolve()),
                 str(speakers if speakers is not None else -1),str(result)]
        try:
            completed=subprocess.run(command,capture_output=True,timeout=max(60,min(900,len(y)/SR*4+30)),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            if completed.returncode==0 and result.is_file():
                data=vr.load_json(result)
                return data["rows"],data["info"]
            reason=f"Native diarization worker exited with status {completed.returncode}."
        except (OSError,subprocess.TimeoutExpired,ValueError,KeyError) as exc:
            reason=f"Native diarization worker failed: {type(exc).__name__}"
    if speakers is not None and speakers>10:
        raise vr.VideoError(reason+" Embedding fallback supports at most 10 requested speakers.")
    from faster_whisper.vad import VadOptions,get_speech_timestamps
    regions=[{"start":r["start"]/SR,"end":r["end"]/SR}
             for r in get_speech_timestamps(y,VadOptions(min_speech_duration_ms=150,
                 min_silence_duration_ms=180,speech_pad_ms=30),sampling_rate=SR)]
    if not regions:
        return [],{"method":"vad_only","speaker_count":0,"requested_speakers":speakers,
                   "native_failure":reason,"overlap_supported":False}
    rows,info=embedding_diarize(y,regions,embedding,speakers)
    return rows,{**info,"native_failure":reason,"fallback":True}


def speaker_extractor(embedding):
    import sherpa_onnx as so
    from model_runtime import POOL,file_identity
    identity=file_identity(embedding)
    return POOL.get("speaker-embedding",identity,"cpu",
        lambda:so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(
            model=str(embedding),num_threads=4)),
        estimated=sum(s for _,s,_ in identity)*3)


def embedding_diarize(y, activity, embedding, speakers):
    """Re-cluster short speech windows when a known multi-speaker mix collapses.

    The initial diarization supplies speech activity only, not speaker labels.
    No subtitle, transcript, visual feature or reference label enters clustering.
    This alternative assumes one dominant speaker at a time.
    """
    import numpy as np
    import sherpa_onnx as so
    from sklearn.cluster import KMeans,AgglomerativeClustering

    requested=speakers
    if speakers is not None and not 1 <= speakers <= 10:
        raise vr.VideoError("Embedding-window recovery supports a known count of 1–10.")
    duration=len(y)/SR
    if duration>45*60:
        raise vr.VideoError("Embedding-window recovery is limited to 45-minute recordings.")
    speech=[]
    for row in sorted(activity,key=lambda x:x["start"]):
        a,b=max(0,row["start"]),min(duration,row["end"])
        if b<=a:
            continue
        if speech and a<=speech[-1][1]+.12:
            speech[-1]=(speech[-1][0],max(b,speech[-1][1]))
        else:
            speech.append((a,b))
    extractor=speaker_extractor(embedding)
    cells=[]
    vectors=[]
    step,window=1.0,2.8
    for a,b in speech:
        if b-a<.55:
            continue
        count=max(1,int(math.ceil((b-a)/step)))
        for i in range(count):
            lo=a+(b-a)*i/count
            hi=a+(b-a)*(i+1)/count
            center=(lo+hi)/2
            start=max(a,min(center-window/2,b-window))
            end=min(b,start+window)
            samples=np.ascontiguousarray(y[round(start*SR):round(end*SR)],dtype=np.float32)
            stream=extractor.create_stream()
            stream.accept_waveform(SR,samples)
            stream.input_finished()
            if not extractor.is_ready(stream):
                continue
            z=np.asarray(extractor.compute(stream),dtype=np.float32)
            norm=float(np.linalg.norm(z))
            if norm>0 and np.isfinite(z).all():
                cells.append((lo,hi))
                vectors.append(z/norm)
    if not vectors:
        raise vr.VideoError("No speech windows suitable for speaker embeddings.")
    if speakers is not None and speakers>1 and len(vectors)<speakers*2:
        raise vr.VideoError("Not enough speech windows for the requested speaker count.")
    X=np.asarray(vectors)
    if speakers is None:
        if len(X)==1:
            initial=np.zeros(1,dtype=int)
        else:
            initial=AgglomerativeClustering(n_clusters=None,metric="cosine",
                        linkage="average",distance_threshold=.45).fit_predict(X)
        unique=np.unique(initial)
        speakers=len(unique)
        centers=np.stack([X[initial==i].mean(axis=0) for i in unique])
    else:
        km=KMeans(n_clusters=speakers,n_init=20,random_state=0).fit(X)
        centers=km.cluster_centers_
    centers/=np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-8)
    similarities=X@centers.T
    costs=1-similarities
    back=np.zeros((len(X),speakers),dtype=int)
    dp=costs[0].copy()
    for i in range(1,len(X)):
        gap=cells[i][0]-cells[i-1][1]
        penalty=.035 if gap>.2 else .18
        edges=dp[:,None]+penalty*(1-np.eye(speakers))
        back[i]=edges.argmin(axis=0)
        dp=edges.min(axis=0)+costs[i]
    labels=np.zeros(len(X),dtype=int)
    labels[-1]=dp.argmin()
    for i in range(len(X)-1,0,-1):
        labels[i-1]=back[i,labels[i]]
    names={}
    turns=[]
    margins=[]
    for i,((a,b),label) in enumerate(zip(cells,labels)):
        label=int(label)
        if label not in names:
            names[label]="SPEAKER_%02d"%(len(names)+1)
        name=names[label]
        margin=float(similarities[i,label]-max((similarities[i,j] for j in range(speakers) if j!=label),default=similarities[i,label]))
        margins.append(margin)
        if turns and turns[-1]["speaker"]==name and a-turns[-1]["end"]<=.13:
            turns[-1]["end"]=round(b,3)
        else:
            turns.append({"start":round(a,3),"end":round(b,3),"speaker":name})
    return turns,{"method":"sherpa-embedding-windows","speaker_count":len(names),
                  "requested_speakers":requested,"overlap_supported":False,"device":"cpu",
                  "embedding_model":str(embedding),"window_seconds":window,"step_seconds":step,
                  "median_embedding_margin":round(float(np.median(margins)),4),
                  "note":"Speaker clustering from local audio embeddings; boundaries approximate, simultaneous speech is not resolved."}


def align_segments(segments, activity):
    output=[]
    for row in segments:
        a,b=row["start"],row["end"]
        weights={}
        for t in activity:
            overlap=max(0,min(b,t["end"])-max(a,t["start"]))
            if overlap:
                weights[t["speaker"]]=weights.get(t["speaker"],0)+overlap
        total=sum(weights.values())
        ranked=sorted(weights.items(),key=lambda x:-x[1])
        coverage=min(1,total/max(b-a,.001))
        best=ranked[0][1]/total if ranked else 0
        label=ranked[0][0] if best>=.67 and coverage>=.30 else "UNKNOWN"
        item=dict(row,speaker=label,speaker_coverage=round(coverage,3),
            speaker_candidates=[{"speaker":n,"overlap_seconds":round(v,3)} for n,v in ranked])
        ids={t.get("source_speaker_id") for t in activity if t["speaker"]==label}
        if len(ids)==1 and None not in ids:
            item["source_speaker_id"]=next(iter(ids))
        else:
            item.pop("source_speaker_id",None)
        if row.get("words"):
            item["words"]=align_segments(row["words"],activity)
        output.append(item)
    return output


def activity_diagnostics(activity, requested=None):
    """Report degenerate clusters without equating label coverage with accuracy."""
    events=[]
    for row in activity:
        if row["end"]>row["start"]:
            events.extend([(row["start"],row["speaker"],1),(row["end"],row["speaker"],-1)])
    active={}
    totals={}
    exclusive={}
    previous=None
    for time,speaker,delta in sorted(events):
        if previous is not None and time>previous:
            labels=[k for k,v in active.items() if v>0]
            for label in labels:
                totals[label]=totals.get(label,0)+(time-previous)
                if len(labels)==1:
                    exclusive[label]=exclusive.get(label,0)+(time-previous)
        active[speaker]=active.get(speaker,0)+delta
        previous=time
    notes=[]
    if requested is not None and len(totals)!=requested:
        notes.append("Observed cluster count differs from the requested count.")
    if len(totals)>1 and any(exclusive.get(k,0)<max(.5,.05*v) for k,v in totals.items()):
        notes.append("At least one cluster has almost no exclusive speech. Review role attribution; overlapping or similar voices can cause this pattern.")
    if len(totals)>1 and min(totals.values())<.03*max(totals.values()):
        notes.append("Very unequal cluster durations. This may be genuine, but cannot establish reliable separation.")
    return {"speaker_seconds":{k:round(v,3) for k,v in totals.items()},
            "exclusive_speaker_seconds":{k:round(exclusive.get(k,0),3) for k in totals},
            "quality_notes":notes,"requires_review":bool(notes)}


def diarize(source, cache_dir=None, speakers=None, pipeline=None, segments_path=None, refresh=False,
            device="auto", cookiefile=None, backend="auto"):
    root=vr.cache_root(cache_dir)
    src,local,directory=vr.source_cache(source,root)
    meta=vr.metadata(src,local,directory,cookiefile)
    pipeline=pipeline or os.environ.get("VIDEO_READER_DIARIZATION_PIPELINE")
    segmentation,embedding=sherpa_paths()
    if backend=="auto":
        backend="pyannote" if pipeline else "sherpa" if segmentation.is_file() and embedding.is_file() else "unavailable"
    if backend not in ("sherpa","pyannote","acoustic","embedding"):
        raise vr.VideoError("No trained local diarization backend configured. Install the optional sherpa-onnx models or configure a local pyannote pipeline. Acoustic clustering is experimental and must be explicitly selected.")
    if backend in ("sherpa","embedding") and not (segmentation.is_file() and embedding.is_file()):
        raise vr.VideoError("Both local sherpa-onnx diarization model files are required.")
    if backend=="embedding" and (speakers is None or not 2<=speakers<=10):
        raise vr.VideoError("Embedding-window recovery requires --speakers 2–10.")
    if backend=="pyannote" and not pipeline:
        raise vr.VideoError("A local pyannote pipeline is required.")
    identity=[(str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in (segmentation,embedding) if p.is_file()] if backend in ("sherpa","embedding") else []
    key=hashlib.sha256(json.dumps([VERSION,speakers,pipeline,device,backend,identity]).encode()).hexdigest()[:16]
    folder=directory/("diarization-"+key)
    folder.mkdir(exist_ok=True)
    activity_path=folder/"speaker_activity.json"
    info_path=folder/"diarization.json"
    if activity_path.is_file() and info_path.is_file() and not refresh:
        activity=vr.load_json(activity_path)
        info=vr.load_json(info_path)
    else:
        from audio_clock import full_audio
        audio,timing=full_audio(src,local,directory,cookiefile)
        y=decode(audio)
        if backend=="pyannote":
            activity,info=pyannote_diarize(y,pipeline,speakers,device)
        elif backend in ("sherpa","embedding"):
            activity,info=sherpa_diarize(y,segmentation,embedding,speakers)
            if backend=="embedding":
                primary=activity_diagnostics(activity,speakers)
                activity,info=embedding_diarize(y,activity,embedding,speakers)
                info["initial_diagnostics"]=primary
        else:
            activity,info=acoustic_diarize(y,speakers)
        info["audio_timing"]=timing
        vr.write_json(activity_path,activity)
        vr.write_json(info_path,info)
    if backend=="sherpa" and speakers is not None and 2<=speakers<=10:
        diagnostics=activity_diagnostics(activity,speakers)
        if diagnostics["requires_review"]:
            # Preserve the initial output; compute and cache the alternative separately.
            recovery=folder/"embedding-recovery-v1"
            recovery.mkdir(exist_ok=True)
            rp,ip=recovery/"speaker_activity.json",recovery/"diarization.json"
            try:
                if rp.is_file() and ip.is_file() and not refresh:
                    recovered,details=vr.load_json(rp),vr.load_json(ip)
                else:
                    from audio_clock import full_audio
                    audio,timing=full_audio(src,local,directory,cookiefile)
                    y=decode(audio)
                    recovered,details=embedding_diarize(y,activity,embedding,speakers)
                    details["audio_timing"]=timing
                    vr.write_json(rp,recovered)
                    vr.write_json(ip,details)
                review=activity_diagnostics(recovered,speakers)
                if not review["requires_review"] and details.get("median_embedding_margin",0)>=.06:
                    info={**details,"initial_method":info["method"],"initial_diagnostics":diagnostics,
                          "initial_speaker_activity":str(activity_path)}
                    activity=recovered
                    activity_path=rp
                    folder=recovery
            except Exception as exc:
                # An optional recovery failure must not erase the original result.
                info={**info,"recovery_error":f"{type(exc).__name__}: {exc}"}
    result={"source":src,**info,**activity_diagnostics(activity,speakers),
            "speaker_activity":str(activity_path),"activity_count":len(activity)}
    if segments_path:
        original=Path(segments_path).resolve()
        align_key=hashlib.sha256(str(original).encode()+original.read_bytes()).hexdigest()[:16]
        aligned_dir=folder/align_key
        aligned_dir.mkdir(exist_ok=True)
        aligned=align_segments(vr.load_json(original),activity)
        seg=aligned_dir/"segments.json"
        transcript=aligned_dir/"transcript.txt"
        vr.write_json(seg,aligned)
        transcript.write_text("\n".join(f"[{vr.timestamp(r['start'])} - {vr.timestamp(r['end'])}] {r['speaker']}: {r['text']}" for r in aligned)+"\n",encoding="utf-8")
        result.update(raw_segments=str(original),segments=str(seg),transcript=str(transcript),
                      assigned_count=sum(r["speaker"]!="UNKNOWN" for r in aligned),segment_count=len(aligned))
    vr.cache.touch_result(result)
    return result


def augment(transcript, source, cache_dir=None, speakers=None, pipeline=None,
            refresh=False, device="auto", cookiefile=None, backend="auto"):
    d=diarize(source,cache_dir,speakers,pipeline,transcript["segments"],refresh,device,cookiefile,backend)
    return {**transcript,"raw_segments":transcript["segments"],"raw_transcript":transcript["transcript"],
            "segments":d["segments"],"transcript":d["transcript"],
            "speaker_activity":d["speaker_activity"],"diarization":d}


def evidence(source,start=0,end=15,step=3,cache_dir=None,segments_path=None,
             activity_path=None,include_frames=True,cookiefile=None):
    import numpy as np
    if not (0<=start<end and end-start<=90 and .5<=step<=15):
        raise vr.VideoError("Select a range up to 90 seconds, with a 0.5–15 second evidence interval.")
    src,local,directory=vr.source_cache(source,vr.cache_root(cache_dir))
    meta=vr.metadata(src,local,directory,cookiefile)
    from audio_clock import render_clip,describe_source
    from adaptive_observation import _key
    media=vr.acquire_media(src,local,directory,"audio",cookiefile)
    folder=directory/"audio-window"/_key(["evidence-pts-v1",start,end,SR])
    clip,timing=render_clip(media,start,end,folder,SR)
    y=decode(clip)
    end=min(end,start+len(y)/SR)
    windows=[(float(a),float(min(a+step,end))) for a in np.arange(start,end,step)]
    if len(windows)>24:
        raise vr.VideoError("Use a larger evidence interval (at most 24 windows).")
    rows=vr.load_json(Path(segments_path)) if segments_path else []
    activity=vr.load_json(Path(activity_path)) if activity_path else []
    frames=vr.extract_frames(src,[(a+b)/2 for a,b in windows],cache_dir,cookiefile=cookiefile,max_width=720) if include_frames else [{} for _ in windows]
    result=[]
    for (a,b),frame in zip(windows,frames):
        s=y[round((a-start)*SR):round((b-start)*SR)]
        rms=float(np.sqrt(np.mean(s*s))) if s.size else 0
        peak=float(np.max(np.abs(s))) if s.size else 0
        result.append({"start":a,"end":b,"frame":frame or None,
            "audio":{"rms_dbfs":round(20*math.log10(max(rms,1e-8)),1),
                     "peak_dbfs":round(20*math.log10(max(peak,1e-8)),1)},
            "speech":[r for r in rows if r["end"]>a and r["start"]<b],
            "speaker_activity":[r for r in activity if r["end"]>a and r["start"]<b]})
    output={"source":src,"title":meta.get("title"),"audio_clip":str(clip),
            "clip_source_start":start,"clip_source_end":end,"windows":result,
            "audio_timing":timing,"warnings":[] if timing["complete"] else
                ["Audio contains timestamp gaps or discontinuities; padding is not observed silence."],
            "note":"Aligned evidence, not automatic semantic audiovisual event recognition."}
    if include_frames:
        output["audio_video_clock"]=describe_source(src,local,directory)
    vr.cache.touch_result(output)
    return output
