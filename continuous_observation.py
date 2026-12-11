"""Continuous low-cost visual and audio change measurements.

Uses native PyAV timestamps, OpenCV image operations and SciPy FFTs. A
candidate is a measured change, not an identified action or sound. The
caller retains all candidate intervals while selecting a bounded preview.
"""
from __future__ import annotations

from contextlib import closing
import math
import wave

import frame_decode as decoder


PROBE_SIZE=192


def _image_probe(frame,roi):
    import cv2
    import numpy as np
    rotation=float(getattr(frame,"rotation",0) or 0)
    if roi is None and rotation%360==0:
        return frame.reformat(width=PROBE_SIZE,height=PROBE_SIZE,
                              format="rgb24",interpolation="AREA").to_ndarray()
    from visual_evidence import crop_bounds
    image,_=decoder.frame_image(frame)
    if roi is not None:
        image=image.crop(crop_bounds(roi,*image.size))
    return cv2.resize(np.asarray(image.convert("RGB")),(PROBE_SIZE,PROBE_SIZE),
                      interpolation=cv2.INTER_AREA)


def _difference(left,right):
    import cv2
    # Global and local changes are both measured, in color. Area resampling
    # provides block means without a per-pixel Python loop.
    grid=cv2.resize(cv2.absdiff(left,right),(32,32),interpolation=cv2.INTER_AREA)
    values=grid.mean(axis=2)/255.
    y,x=divmod(int(values.argmax()),32)
    return float(values.mean()),float(values[y,x]),[x/32,y/32,1/32,1/32]


def _same(left,right):
    if left is None or right is None:
        return False
    mean,local,_=_difference(left,right)
    return mean<.012 and local<.055


def scan_video(media,start,end,roi=None,on_frame=None):
    """Scan every native frame in a bounded interval; do not save every image."""
    if not 0<=start<=end or end-start>120.000001:
        raise ValueError("Native scan requires a bounded interval of up to 120 seconds.")
    point=start==end
    stats={}
    trace=[]
    events=[]
    baseline=[]
    active=None
    previous,reference=None,None
    prev_info=None
    last_image=None
    duration=end-start
    n=max(1,min(6,math.ceil(duration/20)+1))
    grid=[start+duration*i/max(1,n-1) for i in range(n)]
    grid_index=0

    def finish(event):
        if event is not None:
            event["id"]=len(events)+1
            event["end"]=(event["after"] or event["last"])["actual_time"]
            events.append(event)

    with closing(decoder.iter_native(media,start,None if point else end,stats)) as sequence:
        for frame,info in sequence:
            t=info["actual_time"]
            if on_frame is not None:
                on_frame(frame,info)
            image=_image_probe(frame,roi)
            if prev_info is None:
                baseline.append((info,image))
                grid_index=1
                trace.append([t,0.,0.,0.,0.])
                previous=reference=image
                prev_info=info
                last_image=image
                if point:
                    break
                continue
            while grid_index<len(grid) and t>=grid[grid_index]:
                if not any(_same(image,old) for _,old in baseline):
                    baseline.append((info,image))
                grid_index+=1
            gm,lm,region=_difference(previous,image)
            gc,lc,region_c=_difference(reference,image)
            adjacent=max(gm/.022,lm/.10)
            cumulative=max(gc/.035,lc/.14)
            score=max(adjacent,cumulative)
            trace.append([t,round(gm,5),round(lm,5),round(gc,5),round(lc,5)])
            # Keep a persistent reference until accumulated change crosses
            # the threshold. Slow changes are not erased every frame.
            if cumulative>=1:
                reference=image
            if score>=1:
                if active is not None and (t-active["last"]["actual_time"]>.12 or
                                           t-active["start"]>1.0):
                    finish(active)
                    active=None
                if active is None:
                    active={"start":prev_info["actual_time"],"before":prev_info,
                            "first_changed":info,"peak":info,"peak_before":prev_info,
                            "last":info,"after":None,"score":-1.}
                active["last"]=info
                active["after"]=None
                if score>active["score"]:
                    active.update(score=round(score,5),peak=info,peak_before=prev_info,
                                  adjacent_mean=round(gm,5),adjacent_local=round(lm,5),
                                  cumulative_mean=round(gc,5),cumulative_local=round(lc,5),
                                  region=region if adjacent>=cumulative else region_c,
                                  trigger="adjacent" if adjacent>=cumulative else "cumulative")
            elif active is not None:
                if active["after"] is None:
                    active["after"]=info
                if t-active["last"]["actual_time"]>.12:
                    finish(active)
                    active=None
            previous,prev_info,last_image=image,info,image
    finish(active)
    if not baseline:
        raise ValueError("No decoded video frame in the requested scope.")
    if prev_info is not None and not any(_same(last_image,x) for _,x in baseline):
        baseline.append((prev_info,last_image))
    # Distinct sampled images cover the interval, with priority given to
    # both sides of high-change events. All unshown candidates remain indexed.
    selected={}
    def add(info,detail):
        if info is None:
            return
        key=info["presentation_time"]
        if key in selected:
            selected[key]["detail"]|=detail
        elif len(selected)<12:
            selected[key]={**info,"detail":detail}
    for info,_ in baseline[:4]:
        add(info,point or roi is not None)
    ranked=sorted(events,key=lambda e:(-e["score"],e["start"]))
    highlighted=[]
    # Spread the limited preview across time; don't spend every image on
    # consecutive peaks from the same busy portion of a long clip.
    for event in ranked:
        if len(highlighted)>=3 or len(selected)>=10:
            break
        if any(abs(event["peak"]["actual_time"]-old["peak"]["actual_time"])<
               min(2.,max(.25,duration/12)) for old in highlighted):
            continue
        highlighted.append(event)
        for key in ("first_changed","peak_before","peak"):
            add(event[key],True)
    for event in highlighted:
        for key in ("before","after"):
            add(event[key],True)
    records=[]
    for e in events:
        records.append({
            "id":e["id"],"start":e["start"],"end":e["end"],
            "peak_time":e["peak"]["actual_time"],
            "peak_before_time":e["peak_before"]["actual_time"],
            "first_change_time":e["first_changed"]["actual_time"],
            "peak_pts":e["peak"]["pts"],"time_base":e["peak"]["time_base"],
            "peak_presentation_time":e["peak"]["presentation_time"],
            **{k:e[k] for k in ("score","adjacent_mean","adjacent_local",
                                "cumulative_mean","cumulative_local","region","trigger")},
        })
    stats.update(requested_start=start,requested_end=end,
                 mode="native_frame_scan" if not point else "single_frame",
                 probe_resolution=[PROBE_SIZE,PROBE_SIZE],
                 complete=bool(point or stats["reached_boundary"]) and stats["missing_pts"]==0)
    return {"scan":stats,"events":records,
            "chosen":sorted(selected.values(),key=lambda r:r["actual_time"]),
            "preview_event_ids":[e["id"] for e in highlighted],
            "trace":trace,
            "trace_columns":["time","adjacent_mean","adjacent_local","cumulative_mean","cumulative_local"]}


def audio_probe(path,start,end):
    """Measure every 20ms PCM block; retain level, peak and spectral transitions."""
    import numpy as np
    from scipy.fft import rfft
    with wave.open(str(path),"rb") as f:
        rate=f.getframerate()
        channels=f.getnchannels()
        if f.getsampwidth()!=2:
            raise ValueError("Expected decoded 16-bit PCM.")
        pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").reshape(-1,channels).astype(np.float32)/32768.
    if not len(pcm):
        raise ValueError("Empty audio window.")
    hop=max(1,round(rate*.02))
    n=math.ceil(len(pcm)/hop)
    counts=np.minimum(hop,len(pcm)-np.arange(n)*hop)
    step=hop/rate
    padded=np.pad(pcm,((0,n*hop-len(pcm)),(0,0)))
    blocks=padded.reshape(n,hop,channels)
    power=np.sum(blocks*blocks,axis=1)/counts[:,None]
    rms=np.sqrt(power)
    peaks=np.max(np.abs(blocks),axis=1)
    db=20*np.log10(np.maximum(rms,1e-8))
    peak_db=20*np.log10(np.maximum(peaks,1e-8))
    flux=np.zeros(n,dtype=np.float32)
    hann=np.hanning(hop).astype(np.float32)
    # Spectral distribution change detects transitions at similar loudness.
    # Per-channel spectra avoid cancellation between stereo channels.
    for c in range(channels):
        previous=None
        for i in range(0,n,128):
            spectrum=np.abs(rfft(blocks[i:i+128,:,c]*hann,axis=1))
            spectrum/=np.maximum(spectrum.sum(axis=1,keepdims=True),1e-8)
            if previous is not None:
                flux[i]=max(flux[i],float(np.abs(spectrum[0]-previous).sum()*.5))
            if len(spectrum)>1:
                delta=np.abs(np.diff(spectrum,axis=0)).sum(axis=1)*.5
                flux[i+1:i+len(spectrum)]=np.maximum(flux[i+1:i+len(spectrum)],delta)
            previous=spectrum[-1]
    def times(i):
        return round(start+i*step,9),round(min(end,start+(i*hop+counts[i])/rate),9)
    fine=[]
    events=[]
    active=None
    for i in range(n):
        a,b=times(i)
        if b<=a:
            continue
        level=float(db[i].max())
        pk=float(peak_db[i].max())
        delta=float(np.max(np.abs(db[i]-db[i-1]))) if i else 0.
        crest=float(np.max(peak_db[i]-db[i]))
        spectral=float(flux[i])
        fine.append([a,b,round(level,2),round(pk,2),round(spectral,5)])
        reasons=[]
        if i and delta>=7 and max(pk,float(peak_db[i-1].max()))>-55:
            reasons.append("level_change")
        if pk>-48 and crest>=16:
            reasons.append("impulse_candidate")
        if i and spectral>=.32 and max(level,float(db[i-1].max()))>-52:
            reasons.append("spectral_change")
        if reasons:
            score=max(delta/7 if "level_change" in reasons else 0,
                      crest/16 if "impulse_candidate" in reasons else 0,
                      spectral/.32 if "spectral_change" in reasons else 0)
            if active is not None and (a-active["end"]>.06 or b-active["start"]>.6):
                events.append(active)
                active=None
            if active is None:
                active={"start":a,"end":b,"peak_time":a,"score":0.,
                        "reasons":[]}
            active["end"]=b
            active["reasons"]=sorted(set(active["reasons"]+reasons))
            if score>active["score"]:
                active.update(peak_time=a,score=round(score,5),peak_dbfs=round(pk,2),
                              rms_dbfs=round(level,2),spectral_flux=round(spectral,5))
        elif active is not None and a-active["end"]>.06:
            events.append(active)
            active=None
    if active is not None:
        events.append(active)
    # Compact quarter-second aggregate for ordinary timeline lookup.
    coarse=[]
    for j in range(0,n,12):
        k=min(j+12,n)
        a=times(j)[0]
        b=times(k-1)[1]
        if b<=a:
            continue
        weights=counts[j:k,None]
        value=float(np.sqrt(np.sum(power[j:k]*weights)/(weights.sum()*channels)))
        peak=float(peaks[j:k].max())
        coarse.append({"start":a,"end":b,"rms_dbfs":round(20*np.log10(max(value,1e-8)),2),
                       "peak_dbfs":round(20*np.log10(max(peak,1e-8)),2)})
    for i,event in enumerate(events):
        event["id"]=i+1
    ranking=sorted(events,key=lambda x:x["score"],reverse=True)
    refined=[{"start":e["start"],"end":e["end"],"step":step,
              "reasons":e["reasons"],"peak_time":e["peak_time"],
              "levels":[{"start":r[0],"end":r[1],"rms_dbfs":r[2],"peak_dbfs":r[3],
                         "spectral_flux":r[4]} for r in fine if r[1]>e["start"] and r[0]<e["end"]]}
             for e in ranking[:6]]
    peak=float(np.abs(pcm).max())
    rms_all=float(np.sqrt(np.mean(pcm*pcm)))
    return {"version":2,"rms_dbfs":round(20*np.log10(max(rms_all,1e-8)),2),
            "peak_dbfs":round(20*np.log10(max(peak,1e-8)),2),"near_silent":bool(peak<1e-4),
            "precision":{"coarse_step":12*step,"fine_step":step,"levels":coarse,
                         "fine_columns":["start","end","max_channel_rms_dbfs","max_channel_peak_dbfs","spectral_flux"],
                         "fine_levels":fine,"events":events,"refined":refined,
                         "sample_count":len(pcm),"channels":channels,
                         "observed_start":start,"observed_end":min(end,start+len(pcm)/rate)}}
