"""CLAP retrieval of actual, timestamped PCM rather than classifier labels."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import tempfile
import wave

import cache_policy as cache
import video_reader as vr
from model_runtime import POOL,file_identity
from semantic_retrieval import _configured,_roots,_model_key,_normalized,_cached_vectors

VERSION="clap-onnx-v1"
PAGE=48
RATE=48000
REQUIRED=("config.json","preprocessor_config.json","tokenizer.json",
          "onnx/audio_model_quantized.onnx","onnx/text_model_quantized.onnx")


def model_path():
    configured=_configured("audio_embedding_model","VIDEO_READER_AUDIO_EMBEDDING_MODEL")
    roots=[configured] if configured else [p/"clap-htsat-unfused" for p in _roots()]
    for p in roots:
        if p and all((p/n).is_file() and (p/n).stat().st_size for n in REQUIRED):
            try:
                if vr.load_json(p/"config.json").get("model_type")=="clap":
                    return p.resolve()
            except (OSError,ValueError):
                pass
    return None


class Encoder:
    def __init__(self,root,kind):
        import onnxruntime as ort
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        self.kind=kind
        self.session=ort.InferenceSession(str(root/"onnx"/(kind+"_model_quantized.onnx")),
                        sess_options=options,providers=["CPUExecutionProvider"])
        expected_in="input_features" if kind=="audio" else "input_ids"
        expected_out=kind+"_embeds"
        if [x.name for x in self.session.get_inputs()]!=[expected_in] or expected_out not in [
                x.name for x in self.session.get_outputs()]:
            raise ValueError("Unsupported CLAP quantized ONNX input/output schema.")
        self.input,self.output=expected_in,expected_out
        if kind=="audio":
            from transformers import ClapFeatureExtractor
            self.processor=ClapFeatureExtractor.from_pretrained(str(root),local_files_only=True)
            if self.processor.sampling_rate!=RATE:
                raise ValueError("Unexpected CLAP sampling rate.")
        else:
            from tokenizers import Tokenizer
            self.processor=Tokenizer.from_file(str(root/"tokenizer.json"))
            self.processor.enable_truncation(max_length=77)

    def encode(self,values):
        import numpy as np
        result=[]
        if self.kind=="audio":
            for i in range(0,len(values),4):
                # The upstream short-clip repeat/padding policy is deterministic;
                # never truncate randomly or extend the observed source scope.
                features=self.processor(values[i:i+4],sampling_rate=RATE,
                            padding="repeatpad",truncation="rand_trunc",return_tensors="np")
                result.append(self.session.run([self.output],
                    {self.input:np.ascontiguousarray(features["input_features"],dtype=np.float32)})[0])
        else:
            # This export has no attention-mask input. Encode each query
            # separately so padded tokens never change the representation.
            for value in values:
                ids=np.asarray([self.processor.encode(value).ids],dtype=np.int64)
                result.append(self.session.run([self.output],{self.input:ids})[0])
        return _normalized(np.concatenate(result,axis=0))


def _encoder(path,kind):
    files=[path/"config.json",path/"onnx"/(kind+"_model_quantized.onnx"),
           path/("preprocessor_config.json" if kind=="audio" else "tokenizer.json")]
    identity=file_identity(*files)
    key=_model_key(VERSION+"-"+kind,identity)
    engine=POOL.get("semantic-audio-"+kind,(identity,),"cpu",lambda:Encoder(path,kind),
                    estimated=sum(v[1] for v in identity)*3)
    return key,engine


def _assets(db,source,local,directory):
    """Validated PCM assets, with an optional matching cached native source."""
    import audio_clock as ac
    media=ac.existing_media(source,local,directory,"audio")
    signature=None
    if media is not None:
        try:
            signature=list(ac._signature(media))
        except OSError:
            media=None
    result=[]
    for (rel,) in db.execute("SELECT DISTINCT artifact FROM coverage WHERE mode='decoded_audio_samples'"):
        side=directory/rel
        if side.name!="audio-timing.json" or not cache._safe_chain(directory,side):
            continue
        try:
            d=vr.load_json(side)
            if d.get("timestamp_basis")!=ac.BASIS or d.get("schema")!=ac.SCHEMA:
                continue
            native=media if signature is not None and d.get("media_identity")==signature else None
            wav=side.parent/"source-audio.wav"
            valid=False
            if cache._safe_chain(directory,wav):
                with wave.open(str(wav),"rb") as f:
                    valid=(f.getnframes(),f.getframerate(),f.getnchannels(),f.getsampwidth())==(
                        d["sample_count"],d["sample_rate"],d["channels"],2)
                valid=valid and wav.stat().st_size==d["wav_size"]
            if valid or native:
                result.append({"side":side,"timing":d,"wav":wav if valid else None,"native":native})
        except (OSError,ValueError,KeyError,TypeError,EOFError,wave.Error):
            continue
    return result


def _cover(asset,a,b):
    return any(float(x)<=a+1e-8 and float(y)>=b-1e-8
               for x,y in asset["timing"].get("observed_ranges",[]))


def _select(assets,a,b):
    choices=[x for x in assets if _cover(x,a,b)]
    def quality(x):
        d=x["timing"]
        rate=d["native_sample_rate"] if x["native"] else d["sample_rate"]
        channels=d["source_channels"] if x["native"] else d["channels"]
        native_cached=x["wav"] is not None and d["sample_rate"]==rate and d["channels"]==channels
        return (rate,channels,native_cached)
    return max(choices,key=quality) if choices else None


def _windows(assets,start,end):
    spans=[]
    for asset in assets:
        for lo,hi in asset["timing"].get("observed_ranges",[]):
            a,b=max(float(lo),start),min(float(hi),end)
            if b-a>=.2:
                spans.append((a,b))
    # Omit ranges contained by a larger one, not gaps between observed assets.
    distinct=[]
    right=-math.inf
    for a,b in sorted(set(spans),key=lambda p:(p[0],-p[1])):
        if b<=right:
            continue
        distinct.append((a,b))
        right=b
    windows=set()
    for a,b in distinct:
        def add(x,y):
            # Preserve the requested/observed boundaries; rounding only
            # serves deduplication, never extends outside the valid range.
            lo=max(a,math.ceil(x*1e6-1e-7)/1e6)
            hi=min(b,math.floor(y*1e6+1e-7)/1e6)
            if hi-lo>=.199999:
                windows.add((lo,hi))
        if b-a<=10:
            add(a,b)
        for width in (2.,5.,10.):
            if b-a<width:
                continue
            step=width/2
            for i in range(int(math.floor((b-a-width)/step+1e-7))+1):
                x=a+i*step
                add(x,x+width)
            add(b-width,b)
    return sorted(windows)


def _event_windows(assets,start,end):
    """Reuse measured acoustic intervals as extra semantic candidates."""
    from audio_events import observe
    candidates={}
    stats={"scanned_assets":0,"unavailable_assets":0,"short_intervals":0}
    for asset in assets:
        timing=asset["timing"]
        if not any(lo<end and hi>start for lo,hi in timing["observed_ranges"]):
            continue
        # The normal observation path retains bounded PCM windows. Never
        # download or reconstruct a whole evicted recording merely to find
        # extra event proposals during a cache lookup.
        if asset["wav"] is None or timing["end"]-timing["start"]>30.001:
            stats["unavailable_assets"]+=1
            continue
        try:
            data=observe(asset["wav"],timing)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            stats["unavailable_assets"]+=1
            continue
        stats["scanned_assets"]+=1
        for row in data["events"]:
            a=max(start,row["start"])
            b=min(end,row["end"])
            if b<=a:
                continue
            if b-a<.08-1e-8:
                # Still retained in the acoustic index. Extremely short
                # excursions lack enough context for reliable CLAP ranking.
                stats["short_intervals"]+=1
                continue
            if b-a>10 or not _cover(asset,a,b):
                continue
            lo=math.ceil(a*1e6-1e-7)/1e6
            hi=math.floor(b*1e6+1e-7)/1e6
            if hi-lo<.079999:
                continue
            proposal={**row,"scope_clipped":a>row["start"]+1e-7 or b<row["end"]-1e-7,
                      "source_manifest":str(asset["side"].with_name("sound-events.json"))}
            group=candidates.setdefault((lo,hi),[])
            if proposal not in group:
                group.append(proposal)
    stats["eligible_event_intervals"]=len(candidates)
    return candidates,stats


def _read(asset,a,b):
    """Slice native PCM when possible; never score a padded missing interval."""
    import numpy as np
    import audio_clock as ac
    d=asset["timing"]
    native_needed=asset["native"] and (asset["wav"] is None or
                    d["sample_rate"]!=d["native_sample_rate"] or d["channels"]!=d["source_channels"])
    with tempfile.TemporaryDirectory(prefix="video-reader-clap-") if native_needed else nullcontext(None) as tmp:
        if native_needed:
            wav,info=ac.render_clip(asset["native"],a,b,Path(tmp))
            if not info["complete"] or not info["observed_native_samples"]:
                raise ValueError("Native re-decode has timestamp gaps.")
        else:
            wav,info=asset["wav"],d
        if wav is None:
            raise ValueError("Cached audio material unavailable.")
        with wave.open(str(wav),"rb") as f:
            rate=f.getframerate()
            channels=f.getnchannels()
            origin=float(info["start"])
            i=max(0,math.ceil((a-origin)*rate-1e-7))
            j=min(f.getnframes(),math.floor((b-origin)*rate+1e-7))
            if j<=i:
                raise ValueError("No observed samples in candidate interval.")
            f.setpos(i)
            pcm=np.frombuffer(f.readframes(j-i),dtype="<i2").reshape(-1,channels).copy()
        actual_a=origin+i/rate
        actual_b=origin+(i+len(pcm))/rate
        if not _cover(asset,actual_a,actual_b):
            raise ValueError("Candidate extends into missing audio.")
        return pcm,rate,actual_a,actual_b


def _channels(pcm,rate):
    """Represent distinct audible channels, including anti-phase stereo."""
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd
    y=pcm.astype(np.float32)/32768.
    energy=np.sqrt(np.mean(y*y,axis=0))
    chosen=[]
    for i in np.argsort(-energy):
        i=int(i)
        if energy[i]<1e-5:
            continue
        # Equivalent channels need only one model call. Do not cancel stereo.
        duplicate=any(float(np.dot(y[:,i],y[:,j])/
                       max(1e-12,np.linalg.norm(y[:,i])*np.linalg.norm(y[:,j])))>.995
                       and abs(20*math.log10(float(energy[i]/energy[j])))<1
                       for j in chosen)
        if not duplicate:
            chosen.append(i)
        if len(chosen)>=4:
            break
    output=[]
    for i in chosen:
        if rate!=RATE:
            n=gcd(rate,RATE)
            z=resample_poly(y[:,i],RATE//n,rate//n)
        else:
            z=y[:,i]
        z=np.ascontiguousarray(z[:RATE*10],dtype=np.float32)
        if len(z):
            output.append((i+1,z))
    return output


def _vectors(db,key,engine,items):
    contents={}
    keys=[]
    for _,value in items:
        h=hashlib.sha256(value.tobytes()).hexdigest()
        keys.append(h)
        contents.setdefault(h,value)
    matrix,new=_cached_vectors(db,key,list(contents.items()),engine.encode)
    lookup=dict(zip(contents,matrix))
    import numpy as np
    return np.stack([lookup[h] for h in keys]),new


def _excerpt(directory,asset,pcm,rate,a,b):
    """Retain only the top matching real PCM excerpts, not every candidate."""
    digest=hashlib.sha256(pcm.tobytes()).hexdigest()
    key=hashlib.sha256(json.dumps([VERSION,a,b,rate,pcm.shape,digest]).encode()).hexdigest()[:16]
    folder=directory/"audio-window"/key
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"source-audio.wav"
    if not path.exists():
        tmp=folder/"source-audio.tmp.wav"
        with wave.open(str(tmp),"wb") as f:
            f.setparams((pcm.shape[1],2,rate,0,"NONE","not compressed"))
            f.writeframes(pcm.tobytes())
        tmp.replace(path)
    # No new continuous-coverage claim: this is a derived excerpt from
    # an already observed timestamp range, not an independent observation.
    manifest=folder/"manifest.json"
    vr.write_json(manifest,{"kind":"audio_search_excerpt","start":a,"end":b,
        "sample_rate":rate,"channels":pcm.shape[1],"sample_count":len(pcm),
        "timestamp_basis":"decoded_audio_pts_grid","derived_from":str(asset["side"]),
        "audio_clip":str(path),"sha256_pcm":digest})
    cache.touch(path)
    cache.touch(manifest)
    return str(path)


def search(db,source,local,directory,start,end,query,reference,offset,limit):
    import numpy as np
    warnings=[]
    assets=_assets(db,source,local,directory)
    coarse=_windows(assets,start,end)
    event_windows,event_stats=_event_windows(assets,start,end)
    windows=sorted(set(coarse)|set(event_windows))
    size=min(limit,PAGE)
    page=windows[offset:offset+size]
    coverage={"eligible_clips":len(windows),"candidate_offset":offset,
              "attempted_clips":len(page),"scored_clips":0,"silent_clips":0,
              "next_offset":offset+len(page) if offset+len(page)<len(windows) and page else None,
              "scope":"retained_decoded_audio_ranges",
              "coarse_candidate_count":len(coarse),"acoustic_interval_proposals":event_stats}
    result={"audio_matches":[],"coverage":{"audio":coverage},"warnings":warnings}
    path=model_path()
    if not windows:
        warnings.append("No retained PTS-aligned PCM coverage; observe the requested audio range first.")
        return result
    if path is None:
        warnings.append("No complete local CLAP model. Literal sound-label search remains available.")
        coverage["next_offset"]=None
        return result
    if not page:
        return result
    if reference is None and (not query or not query.isascii()):
        warnings.append("CLAP uses English sound descriptions; the multilingual label search remains available.")
        coverage["next_offset"]=None
        return result
    try:
        key,engine=_encoder(path,"audio")
        coverage.update(model=key,new_embeddings=0)
        if reference is not None:
            a,b=reference
            asset=_select(assets,a,b)
            if asset is None:
                warnings.append("Reference audio has no retained continuous decoded coverage.")
                coverage["next_offset"]=None
                return result
            pcm,rate,a,b=_read(asset,a,b)
            refs=_channels(pcm,rate)
            if not refs:
                warnings.append("Reference audio is near silent.")
                coverage["next_offset"]=None
                return result
            q,new=_vectors(db,key,engine,refs)
            coverage.update(reference=[a,b],reference_channels=[i for i,_ in refs],
                            reference_new_embeddings=new)
        else:
            text_key,text_engine=_encoder(path,"text")
            # Match the upstream CLAP zero-shot prompt convention, which
            # anchors an ordinary description in the sound embedding space.
            prompt=query.strip()
            if not prompt.lower().startswith("this is a sound of "):
                prompt="This is a sound of "+prompt.rstrip(".")+"."
            q,new=_cached_vectors(db,text_key,
                       [(hashlib.sha256(prompt.encode()).hexdigest(),prompt)],text_engine.encode)
            coverage["text_model"]=text_key
            coverage["query_prompt"]=prompt
            coverage["new_query_embeddings"]=new
        ranked=[]
        # Bounded memory and inference batch size; reused vectors share the
        # source-local SQLite cache with the other semantic backends.
        for pos in range(0,len(page),4):
            clips=[]
            items=[]
            for a,b in page[pos:pos+4]:
                asset=_select(assets,a,b)
                try:
                    if asset is None:
                        raise ValueError("No single retained waveform covers this window.")
                    pcm,rate,lo,hi=_read(asset,a,b)
                    channels=_channels(pcm,rate)
                    if not channels:
                        coverage["silent_clips"]+=1
                        continue
                    i=len(items)
                    items.extend(channels)
                    clips.append((asset,a,b,lo,hi,rate,pcm.shape[1],i,len(items)))
                except Exception as exc:
                    coverage["failed_clips"]=coverage.get("failed_clips",0)+1
                    if len(warnings)<5:
                        warnings.append(f"Audio candidate {a:g}–{b:g}s unavailable: {exc}")
            if not items:
                continue
            mat,new=_vectors(db,key,engine,items)
            coverage["new_embeddings"]+=new
            scores=mat@q.T
            for asset,a,b,lo,hi,rate,nch,i,j in clips:
                s=scores[i:j]
                row,col=np.unravel_index(np.argmax(s),s.shape)
                channel=items[i+int(row)][0]
                match={"method":"clap-audio-audio" if reference is not None else "clap-audio-text",
                       "cosine":round(float(s[row,col]),6),"matched_channel":channel}
                if (a,b) in event_windows:
                    match["candidate_basis"]="measured_acoustic_interval"
                    match["boundary_candidates"]=event_windows[(a,b)][:8]
                    match["boundary_candidate_count"]=len(event_windows[(a,b)])
                else:
                    match["candidate_basis"]="fixed_context_window"
                if reference is not None:
                    match["reference_channel"]=refs[int(col)][0]
                ranked.append((float(s[row,col]),asset,lo,hi,a,b,rate,nch,match))
        coverage["scored_clips"]=len(ranked)
        coverage["complete"]=offset==0 and len(page)==len(windows) and not coverage.get("failed_clips",0)
        ranked.sort(key=lambda r:(-r[0],r[2],r[3]))
        for score,asset,_,_,a,b,rate,nch,match in ranked[:min(limit,8)]:
            pcm,rate,lo,hi=_read(asset,a,b)
            path=_excerpt(directory,asset,pcm,rate,lo,hi)
            cache.touch(asset["side"])
            if asset["wav"]:
                cache.touch(asset["wav"])
            if asset["native"] and cache._safe_chain(directory,asset["native"]):
                cache.touch(asset["native"])
            result["audio_matches"].append({"id":hashlib.sha256(
                json.dumps(["sound-clip",lo,hi,path]).encode()).hexdigest()[:32],
                "kind":"sound","start":lo,"end":hi,"asset":path,"audio_clip":path,
                "audio_clip_source_start":lo,"sample_rate":rate,"channels":nch,
                "audio_timestamp_basis":"decoded_audio_pts_grid",
                "match":match,"sources":[asset["side"].relative_to(directory).as_posix()]})
    except Exception as exc:
        warnings.append("CLAP waveform retrieval unavailable: "+str(exc)[:400])
        coverage["next_offset"]=None
    return result
