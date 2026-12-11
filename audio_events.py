"""Acoustic interval proposals from observed PCM, without semantic labels."""
from __future__ import annotations

import math
import wave

VERSION=1
STEP=.01
EDGES=(0,125,250,500,1000,2000,4000,8000,16000)


def _blocks(pcm,rate):
    import numpy as np
    from scipy.fft import rfft,rfftfreq
    hop=max(1,round(rate*STEP))
    count=math.ceil(len(pcm)/hop)
    edges=sorted({float(x) for x in EDGES if x<rate/2}|{rate/2})
    freqs=rfftfreq(hop,1/rate)
    weights=np.ones(len(freqs),np.float32)*2
    weights[0]=1
    if hop%2==0:
        weights[-1]=1
    masks=[(freqs>=a)&(freqs<(b if b<rate/2 else b+1e-6)) for a,b in zip(edges,edges[1:])]
    bands=[(a,b) for a,b,m in zip(edges,edges[1:],masks) if m.any()]
    masks=[m for m in masks if m.any()]
    levels=np.empty((count,pcm.shape[1],len(bands)),np.float32)
    # Nonzero endpoints avoid completely suppressing an impulse at a block
    # boundary. Frequency-band assignment remains limited by 10 ms FFT resolution.
    window=np.hamming(hop).astype(np.float32) if hop>2 else np.ones(hop,np.float32)
    norm=hop*max(float((window**2).sum()),1.)
    # Nonoverlapping blocks give explicit sample-grid support.
    for i in range(0,count,128):
        x=pcm[i*hop:min(len(pcm),(i+128)*hop)].astype(np.float32)/32768.
        n=math.ceil(len(x)/hop)
        x=np.pad(x,((0,n*hop-len(x)),(0,0))).reshape(n,hop,-1)
        power=np.abs(rfft(x*window[None,:,None],axis=1))**2
        power*=weights[None,:,None]/norm
        for j,mask in enumerate(masks):
            levels[i:i+n,:,j]=10*np.log10(np.maximum(power[:,mask,:].sum(axis=1),1e-12))
    return levels,bands,hop


def _intervals(levels,baseline):
    import numpy as np
    rise=np.maximum(baseline+10.,-65.)
    sustain=np.maximum(baseline+5.,-70.)
    active=levels>=sustain
    changes=np.diff(np.r_[False,active,False].astype(np.int8))
    for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        values=levels[a:b]
        if np.any(values>=rise):
            yield int(a),int(b),int(a+np.argmax(values)),float(values.max()-baseline)


def measure_pcm(pcm,rate,origin):
    """Return acoustic-excursion hypotheses on one contiguous observed range."""
    import numpy as np
    if pcm.ndim!=2 or not len(pcm):
        return []
    levels,bands,hop=_blocks(pcm,rate)
    # A floor estimated from observed samples, not from missing data.
    baseline=np.percentile(levels,20,axis=0)
    step=hop/rate
    end=origin+len(pcm)/rate
    proposals=[]
    for channel in range(pcm.shape[1]):
        for band,(lo,hi) in enumerate(bands):
            for a,b,peak,excess in _intervals(levels[:,channel,band],baseline[channel,band]):
                proposals.append({"start":origin+a*step,"end":min(end,origin+b*step),
                                  "peak_time":origin+peak*step,"channel":channel+1,"band_hz":[lo,hi],
                                  "peak_dbfs":round(float(levels[peak,channel,band]),2),
                                  "above_floor_db":round(excess,2),
                                  "start_censored":a==0,"end_censored":b==len(levels)})
    # Only combine bands with near-identical intervals, not distinct
    # overlapping events. Keep channels separate.
    groups=[]
    for p in sorted(proposals,key=lambda x:(x["channel"],x["start"],x["end"])):
        group=None
        for g in reversed(groups):
            if g["channel"]!=p["channel"] or p["start"]-g["start"]>step*2.01:
                break
            overlap=min(g["end"],p["end"])-max(g["start"],p["start"])
            if abs(g["end"]-p["end"])<=step*2.01 and overlap>=.7*max(g["end"]-g["start"],p["end"]-p["start"]):
                group=g
                break
        if group is None:
            groups.append({**p,"bands_hz":[p["band_hz"]]})
            continue
        group["bands_hz"].append(p["band_hz"])
        group["start"]=min(group["start"],p["start"])
        group["end"]=max(group["end"],p["end"])
        group["start_censored"]|=p["start_censored"]
        group["end_censored"]|=p["end_censored"]
        if p["above_floor_db"]>group["above_floor_db"]:
            group.update(above_floor_db=p["above_floor_db"],peak_time=p["peak_time"],
                         peak_dbfs=p["peak_dbfs"])
    result=[]
    for g in groups:
        a,b=g["start"],g["end"]
        g.pop("band_hz",None)
        result.append({**g,"start":round(a,9),"end":round(b,9),
                       "peak_time":round(g["peak_time"],9),
                       "onset_bracket":None if g["start_censored"] else [round(max(origin,a-step),9),round(min(end,a+step),9)],
                       "offset_bracket":None if g["end_censored"] else [round(max(origin,b-step),9),round(min(end,b+step),9)],
                       "block_seconds":step,"boundary_basis":"band_energy_excursion"})
    return sorted(result,key=lambda g:(g["start"],g["end"],g["channel"]))


def observe(path,timing):
    """Read observed ranges separately; missing samples cannot define a floor."""
    import numpy as np
    from pathlib import Path
    import video_reader as vr
    import cache_policy as cache
    path=Path(path)
    side=path.parent/"sound-events.json"
    key=[VERSION,timing["media_identity"],timing["start"],timing["end"],
         timing["sample_rate"],timing["channels"],timing["observed_ranges"],
         path.stat().st_size,path.stat().st_mtime_ns]
    if side.is_file():
        try:
            data=vr.load_json(side)
            if data.get("key")==key:
                cache.touch(side)
                return data
        except (OSError,ValueError):
            pass
    events=[]
    with wave.open(str(path),"rb") as f:
        rate,channels=f.getframerate(),f.getnchannels()
        if f.getsampwidth()!=2 or (rate,channels)!=(timing["sample_rate"],timing["channels"]):
            raise ValueError("Acoustic interval scan requires matching 16-bit PCM.")
        for a,b in timing["observed_ranges"]:
            origin=timing["start"]
            i=max(0,math.ceil((a-origin)*rate-1e-7))
            j=min(f.getnframes(),math.floor((b-origin)*rate+1e-7))
            if j<=i:
                continue
            f.setpos(i)
            pcm=np.frombuffer(f.readframes(j-i),dtype="<i2").reshape(-1,channels)
            events.extend(measure_pcm(pcm,rate,origin+i/rate))
    data={"kind":"acoustic_event_intervals","key":key,"audio_timing":timing,
          "events":events,"audio_clip":str(path),
          "note":"Band-energy excursion candidates relative to the observed floor. "
                 "Boundaries are block-resolution measurement brackets, not semantic event labels. "
                 "Persistent sources, overlapping sounds and changes below the floor can be missed. "
                 "Censored endpoints are not estimated transitions."}
    vr.write_json(side,data)
    cache.touch(side)
    return data
