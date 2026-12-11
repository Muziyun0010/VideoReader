"""PCM placement on decoded presentation timestamps.

Preserve the source clock instead of concatenating decoded packets. Zero-filled
missing ranges are explicitly recorded and are not evidence of acoustic silence.
For separately acquired tracks, each container clock remains independently
observed; a shared absolute origin cannot be inferred from matching durations.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import wave

import cache_policy as cache
import frame_decode as fd
import video_reader as vr

SCHEMA=1
BASIS="decoded_audio_pts_grid"
FULL_RATE=16000


def _stream(container,kind):
    streams=container.streams.audio if kind=="audio" else container.streams.video
    return next((s for s in streams if kind=="audio" or not
                 bool(getattr(s.disposition,"attached_pic",0)&s.disposition)),None)


def _signature(path):
    """Ignore cache-touch mtime changes; check size and bounded content samples."""
    p=Path(path)
    size=p.stat().st_size
    with p.open("rb") as f:
        prefix=f.read(65536)
        f.seek(max(0,size-65536))
        suffix=f.read(65536)
    return str(p.resolve()),size,hashlib.sha256(prefix+suffix).hexdigest()


def _complete_cache_media(directory,kind):
    for p in sorted(directory.glob(kind+".*")):
        if cache.MEDIA.fullmatch(p.name) and p.suffix.lower() not in (".part",".ytdl",".tmp",".temp") and ".part" not in p.name and cache._safe_chain(directory,p) and p.stat().st_size:
            yield p


@lru_cache(maxsize=32)
def _probe(signature,kind):
    import av
    path=signature[0]
    with av.open(path) as c:
        s=_stream(c,kind)
        if s is None:
            return None
        origin,origin_kind=fd.presentation_origin(c,s)
        first=next((f for f in c.decode(s) if f.pts is not None and f.time_base is not None),None)
        declared_start=Fraction(s.start_time)*s.time_base-origin if s.start_time is not None and s.time_base else None
        declared_end=declared_start+Fraction(s.duration)*s.time_base if declared_start is not None and s.duration is not None else None
        return {"path":path,"stream_index":s.index,"codec":s.codec_context.name,
                "origin":float(origin),"origin_kind":origin_kind,"time_base":str(s.time_base),
                "declared_start":float(declared_start) if declared_start is not None else None,
                "declared_end":float(declared_end) if declared_end is not None else None,
                "container_duration":float(c.duration/av.time_base) if c.duration is not None else None,
                "first_pts":int(first.pts) if first is not None else None,
                "first_decoded_time":float(Fraction(first.pts)*first.time_base-origin) if first is not None else None,
                **({"sample_rate":first.sample_rate,"channels":len(first.layout.channels)}
                   if kind=="audio" and first is not None else {})}


def probe(path,kind):
    return _probe(_signature(path),kind)


@lru_cache(maxsize=16)
def _decoded_end(signature,kind):
    """Fallback for containers with no stream duration (e.g. Matroska)."""
    import av
    with av.open(signature[0]) as c:
        stream=_stream(c,kind)
        if stream is None:
            return None
        origin,_=fd.presentation_origin(c,stream)
        end=None
        for f in c.decode(stream):
            if f.pts is None or f.time_base is None:
                continue
            t=Fraction(f.pts)*f.time_base-origin
            if kind=="audio":
                duration=Fraction(f.samples,f.sample_rate)
            elif getattr(f,"duration",None):
                duration=f.duration*f.time_base
            else:
                duration=1/stream.average_rate if stream.average_rate else Fraction(0)
            value=t+duration
            end=value if end is None else max(end,value)
        return float(end) if end is not None else None


def local_duration(path,header_duration):
    """Use relative track extent; some muxers expose absolute end as duration."""
    signature=_signature(path)
    ends=[]
    for kind in ("audio","video"):
        p=_probe(signature,kind)
        if p is None:
            continue
        end=p["declared_end"]
        if end is None:
            end=(header_duration if header_duration is not None and p["origin"]==0
                 else _decoded_end(signature,kind))
        if end is not None and end>0:
            ends.append(end)
    return max(ends) if ends else header_duration


def existing_media(source,local,directory,kind):
    if local:
        return Path(source)
    # Keep the established selected-track preference. Reuse a muxed asset
    # only when the separately requested track has not been acquired.
    for p in _complete_cache_media(directory,kind):
        return p
    other="video" if kind=="audio" else "audio"
    for p in _complete_cache_media(directory,other):
        try:
            if probe(p,kind) is not None:
                return p
        except Exception:
            continue
    return None


def describe_source(source,local,directory):
    details={}
    warnings=[]
    for kind in ("audio","video"):
        try:
            path=existing_media(source,local,directory,kind)
            if path is not None:
                track=probe(path,kind)
                if track is not None:
                    details[kind]=track
        except Exception as exc:
            warnings.append(f"{kind} clock unavailable: {exc}")
    a,v=details.get("audio"),details.get("video")
    report={"status":"single_track_observed" if details else "unavailable",
            "tracks":details,"cross_track_offset_seconds":None,
            "warnings":warnings}
    if a and v:
        shared=a["path"]==v["path"] and a["origin"]==v["origin"] and a["origin_kind"]!="assumed-zero"
        report["status"]="shared_container_pts" if shared else "independent_or_unverified_clocks"
        if shared:
            report["cross_track_offset_seconds"]=0.
            if a["first_decoded_time"] is not None and v["first_decoded_time"] is not None:
                report["audio_minus_video_first_sample_seconds"]=a["first_decoded_time"]-v["first_decoded_time"]
        else:
            warnings.append("Separate container clocks: source audio/video offset is not established. Matching starts or durations do not calibrate synchronization.")
        if a["declared_end"] is not None and v["declared_end"] is not None:
            report["declared_audio_minus_video_end_seconds"]=a["declared_end"]-v["declared_end"]
    report["note"]="Container presentation clocks, not measured lip sync. First-sample and end differences describe track extent, not content offset or clock drift."
    return report


def read_clip(folder,start,end,rate=None):
    path=Path(folder)/"source-audio.wav"
    side=Path(folder)/"audio-timing.json"
    try:
        info=vr.load_json(side)
        if info.get("schema")!=SCHEMA or info.get("requested_start")!=float(start) or info.get("requested_end")!=float(end) or info.get("output_rate_requested")!=rate:
            return None
        with wave.open(str(path),"rb") as f:
            if (f.getnframes(),f.getframerate(),f.getnchannels(),f.getsampwidth())!=(info["sample_count"],info["sample_rate"],info["channels"],2):
                return None
        if path.stat().st_size!=info["wav_size"]:
            return None
        source=Path(info["media_identity"][0])
        if source.is_file() and list(_signature(source))!=info["media_identity"]:
            return None
        cache.touch(path)
        cache.touch(side)
        return path,info
    except (OSError,ValueError,KeyError,TypeError,EOFError,wave.Error):
        return None


def reuse_clip(source,local,directory,start,end,folder):
    """Slice a complete native PCM cache only on the identical sample grid.

    Keep the original source clock. Do not reuse resampled audio, infer
    coverage across gaps or substitute nearby timestamps.
    """
    start,end=Fraction(str(start)),Fraction(str(end))
    if not 0<=start<end:
        return None
    directory,folder=Path(directory),Path(folder)
    media=existing_media(source,local,directory,"audio")
    signature=None
    if media is not None:
        try:
            signature=list(_signature(media))
        except OSError:
            return None
    candidates=[]
    for side in (directory/"audio-window").glob("*/audio-timing.json"):
        if side.parent==folder or not cache._safe_chain(directory,side):
            continue
        try:
            info=vr.load_json(side)
            if (info.get("schema")!=SCHEMA or info.get("timestamp_basis")!=BASIS
                    or info.get("missing_timestamp_frames")!=0
                    or info.get("discarded_overlap_samples")!=0
                    or info.get("output_rate_requested") is not None
                    or info.get("missing_ranges") or info.get("sample_rate")!=info.get("native_sample_rate")
                    or info.get("channels")!=info.get("source_channels")
                    or info.get("observed_native_samples")!=info.get("sample_count")
                    or signature is not None and info.get("media_identity")!=signature):
                continue
            origin=Fraction(str(info["start"]))
            rate=int(info["sample_rate"])
            offset=(start-origin)*rate
            # A sub-sample shift could change rounding in the decoder.
            if offset.denominator!=1 or offset<0:
                continue
            count=math.floor((end-start)*rate)
            i=int(offset)
            if count<=0 or i+count>int(info["sample_count"]):
                continue
            # Respect the original observed ranges, not merely WAV length.
            actual_end=start+Fraction(count,rate)
            if not any(float(x)<=float(start)+1e-9 and float(y)>=float(actual_end)-1e-9
                       for x,y in info["observed_ranges"]):
                continue
            candidates.append((int(info["sample_count"]),str(side),i,count,info))
        except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError):
            continue
    if signature is None and len({tuple(c[4]["media_identity"]) for c in candidates})>1:
        return None
    for _,name,i,count,parent in sorted(candidates,key=lambda c:(c[0],c[1])):
        side=Path(name)
        if not cache._safe_chain(directory,side.with_name("source-audio.wav")):
            continue
        hit=read_clip(side.parent,parent["requested_start"],parent["requested_end"])
        if hit is None:
            continue
        path,info=hit
        rate=info["sample_rate"]
        destination=folder/"source-audio.wav"
        tmp=folder/"source-audio.tmp.wav"
        folder.mkdir(parents=True,exist_ok=True)
        try:
            with wave.open(str(path),"rb") as f:
                f.setpos(i)
                raw=f.readframes(count)
                if len(raw)!=count*info["channels"]*2:
                    continue
                with wave.open(str(tmp),"wb") as out:
                    out.setparams((info["channels"],2,rate,0,"NONE","not compressed"))
                    out.writeframes(raw)
            tmp.replace(destination)
            actual_end=float(start+Fraction(count,rate))
            result={**info,"requested_start":float(start),"requested_end":float(end),
                    "start":float(start),"end":actual_end,"sample_count":count,
                    "observed_ranges":[[float(start),actual_end]],"missing_ranges":[],
                    "observed_native_samples":count,"zero_filled_native_samples":0,
                    "first_decoded_pts":None,"last_decoded_pts":None,
                    "first_decoded_time":None,"last_decoded_time":None,
                    "decoded_frames":0,"snapped_timestamp_frames":0,
                    "wav_size":destination.stat().st_size,
                    "derived_from":str(side),"derivation":"native_pcm_slice",
                    "note":"Exact sample-grid slice of fully observed native PCM; no new media decoding. Parent clock-origin uncertainty and timestamp rounding are inherited."}
            vr.write_json(folder/"audio-timing.json",result)
            cache.touch(destination)
            cache.touch(folder/"audio-timing.json")
            return destination,result
        finally:
            if tmp.exists():
                tmp.unlink()
    return None


def _merge(ranges,a,b):
    if b<=a:
        return
    if ranges and ranges[-1][1]==a:
        ranges[-1][1]=b
    else:
        ranges.append([a,b])


def render_clip(media,start,end,folder,rate=None):
    """Write aligned native-rate/channel PCM, or 16 kHz mono for full ASR.

    Missing regions are represented as zero samples with separate coverage.
    Frame placement uses exact rational PTS before rounding to the sample
    grid. A coarse PTS tick can quantize otherwise contiguous samples;
    bounded snapping is disclosed in the timing record.
    """
    import av
    import numpy as np
    from itertools import chain
    start,end=Fraction(str(start)),Fraction(str(end))
    if not 0<=start<end or end-start>7*86400:
        raise vr.VideoError("Invalid audio clock interval.")
    hit=read_clip(folder,start,end,rate)
    if hit is not None:
        return hit
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"source-audio.wav"
    tmp=folder/"source-audio.tmp.wav"
    identity=list(_signature(media))
    container=av.open(str(media))
    try:
        stream=_stream(container,"audio")
        if stream is None:
            raise vr.VideoError("Media has no audio stream.")
        origin,origin_kind=fd.presentation_origin(container,stream)
        declared_end=(Fraction(stream.start_time+stream.duration)*stream.time_base-origin
                      if stream.start_time is not None and stream.duration is not None and stream.time_base else None)
        seeked=False
        if start>2 and stream.time_base:
            try:
                container.seek(math.floor((origin+start-2)/stream.time_base),stream=stream,backward=True,any_frame=False)
                seeked=True
            except Exception:
                container.close()
                container=av.open(str(media))
                stream=_stream(container,"audio")
        seq=iter(container.decode(stream))
        first=next(seq,None)
        # A late seek result is not proof of an actual leading gap.
        if seeked and (first is None or first.pts is None or first.time_base is None or
                       Fraction(first.pts)*first.time_base-origin>start):
            container.close()
            container=av.open(str(media))
            stream=_stream(container,"audio")
            seq=iter(container.decode(stream))
            first=next(seq,None)
        if first is None:
            raise vr.VideoError("No decodable audio frames.")
        native_rate=int(first.sample_rate)
        channels=len(first.layout.channels)
        layout=first.layout.name
        if not native_rate or not channels:
            raise vr.VideoError("Missing audio sample rate or layout.")
        output_rate=int(rate or native_rate)
        output_channels=1 if rate else channels
        count=math.floor((end-start)*native_rate)
        out_count=math.floor((end-start)*output_rate)
        if count<=0 or out_count<=0 or out_count*output_channels*2>=2**32-65536:
            raise vr.VideoError("Audio interval is empty or exceeds the WAV size limit.")
        native_limit=count
        if declared_end is not None:
            native_limit=min(count,max(0,math.ceil((declared_end-start)*native_rate)))
        converter=av.AudioResampler(format="s16",layout=layout,rate=native_rate)
        down=av.AudioResampler(format="s16",layout="mono",rate=output_rate) if rate and (native_rate!=output_rate or channels!=1) else None
        covered=[]
        gaps=[]
        cursor=written=missing_pts=overlap=decoded=snapped=0
        max_snap=0
        prior_end=None
        first_pts=last_pts=None
        first_decoded=last_decoded=None
        with wave.open(str(tmp),"wb") as output:
            output.setparams((output_channels,2,output_rate,0,"NONE","not compressed"))
            def write_output(data):
                nonlocal written
                data=np.asarray(data,dtype="<i2").reshape(-1,output_channels)
                n=min(len(data),out_count-written)
                if n>0:
                    output.writeframesraw(data[:n].tobytes())
                    written+=n
            def write_native(data):
                if down is None:
                    write_output(data)
                    return
                packed=np.ascontiguousarray(data.reshape(1,-1),dtype=np.int16)
                frame=av.AudioFrame.from_ndarray(packed,format="s16",layout=layout)
                frame.sample_rate=native_rate
                for f in down.resample(frame):
                    write_output(f.to_ndarray())
            def gap_to(stop):
                nonlocal cursor
                stop=min(count,stop)
                if stop<=cursor:
                    return
                _merge(gaps,cursor,stop)
                while cursor<stop:
                    n=min(65536,stop-cursor)
                    write_native(np.zeros((n,channels),dtype=np.int16))
                    cursor+=n
            for frame in chain((first,),seq):
                if frame.sample_rate!=native_rate or frame.layout.name!=layout:
                    raise vr.VideoError("Changing audio sample rate or channel layout needs separate clock segments.")
                if frame.pts is None or frame.time_base is None:
                    missing_pts+=1
                    prior_end=None
                    continue
                pts=int(frame.pts)
                tb=frame.time_base
                t=Fraction(pts)*tb-origin
                index=round((t-start)*native_rate)
                # Exact sample-rate clocks do not need snapping. Coarser
                # packet clocks can introduce one timestamp tick of jitter.
                tolerance=math.ceil(tb*native_rate) if tb*native_rate>1 else 0
                if prior_end is not None and index!=prior_end and abs(index-prior_end)<=tolerance:
                    max_snap=max(max_snap,abs(index-prior_end))
                    snapped+=1
                    index=prior_end
                prior_end=index+frame.samples
                if index>=native_limit:
                    break
                if index+frame.samples<=0:
                    continue
                if first_pts is None:
                    first_pts=pts
                    first_decoded=float(t)
                last_pts=pts
                last_decoded=float(t)
                decoded+=1
                lo=max(0,cursor,index)
                hi=min(native_limit,index+frame.samples)
                if index<cursor:
                    overlap+=max(0,min(cursor,index+frame.samples)-max(0,index))
                if hi<=lo:
                    continue
                gap_to(lo)
                # This conversion only changes sample representation, not
                # time or rate; disable resampler timestamp assumptions.
                frame.pts=None
                values=converter.resample(frame)
                pcm=np.concatenate([f.to_ndarray().reshape(-1,channels) for f in values],axis=0)
                if len(pcm)!=frame.samples:
                    raise vr.VideoError("Native PCM conversion changed sample count.")
                write_native(pcm[lo-index:hi-index])
                _merge(covered,lo,hi)
                cursor=hi
                if cursor>=native_limit:
                    break
            gap_to(count)
            if down is not None:
                for f in down.resample(None):
                    write_output(f.to_ndarray())
            # Native/output grids can differ by one sample at the end.
            tail=out_count-written
            if tail>0:
                if tail>4:
                    raise vr.VideoError("Resampler duration disagrees with the source clock.")
                write_output(np.zeros((tail,output_channels),dtype=np.int16))
        tmp.replace(path)
        def seconds(ranges):
            return [[float(start+Fraction(i,native_rate)),float(start+Fraction(j,native_rate))]
                    for i,j in ranges]
        missing=sum(j-i for i,j in gaps)
        info={"schema":SCHEMA,"timestamp_basis":BASIS,"requested_start":float(start),"requested_end":float(end),
              "start":float(start),"end":float(start+Fraction(out_count,output_rate)),
              "sample_rate":output_rate,"native_sample_rate":native_rate,"channels":output_channels,
              "source_channels":channels,"sample_count":out_count,"sample_width_bytes":2,
              "output_rate_requested":rate,"media_identity":identity,"stream_index":stream.index,
              "timeline_origin":float(origin),"origin_kind":origin_kind,"time_base":str(stream.time_base),
              "first_decoded_pts":first_pts,"last_decoded_pts":last_pts,
              "first_decoded_time":first_decoded,"last_decoded_time":last_decoded,
              "declared_stream_end":float(declared_end) if declared_end is not None else None,
              "observed_ranges":seconds(covered),"missing_ranges":seconds(gaps),
              "observed_native_samples":sum(j-i for i,j in covered),"zero_filled_native_samples":missing,
              "missing_timestamp_frames":missing_pts,"discarded_overlap_samples":overlap,
              "decoded_frames":decoded,"snapped_timestamp_frames":snapped,
              "max_timestamp_snap_seconds":max_snap/native_rate,
              "resampler_tail_samples":max(0,tail),
              "complete":not (missing or missing_pts or overlap or origin_kind=="assumed-zero"),
              "wav_size":path.stat().st_size,
              "note":"PCM samples are placed on the container-relative PTS grid; missing ranges are zero-filled, not measured silence."}
        vr.write_json(folder/"audio-timing.json",info)
        cache.touch(path)
        cache.touch(folder/"audio-timing.json")
        return path,info
    finally:
        container.close()
        if tmp.exists():
            tmp.unlink()


def full_audio(source,local,directory,cookiefile=None):
    """Shared timestamp-aligned mono file for full-recording ASR/diarization."""
    media=vr.acquire_media(source,local,directory,"audio",cookiefile)
    p=probe(media,"audio")
    if p is None:
        raise vr.VideoError("No audio stream.")
    end=p.get("declared_end")
    if end is None:
        end=_decoded_end(_signature(media),"audio")
    if end is None or end<=0:
        raise vr.VideoError("Audio duration is unknown; use a bounded observation.")
    key=hashlib.sha256(vr.json.dumps(["full-pts-v1",_signature(media),end,FULL_RATE]).encode()).hexdigest()[:16]
    return render_clip(media,0,end,directory/"audio-window"/key,FULL_RATE)
