"""Source-local association of anonymous speaker tracks using 3D-Speaker.

Only exclusive, decoded speech contributes to a profile. Local diarization
labels remain intact; source IDs and similarity are additional hypotheses.
Profiles never leave this source's managed cache.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path

import cache_policy as cache
import video_reader as vr

VERSION=1
MATCH=.70
NEW=.53
MARGIN=.10


def _unit(x):
    import numpy as np
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        return None
    n=float(np.linalg.norm(x))
    return x/n if n>1e-8 else None


def _exclusive(rows,observed,a,b):
    """Intersect exclusive diarization spans with observed audio coverage."""
    events=defaultdict(list)
    for row in rows:
        label=row.get("speaker")
        lo,hi=max(a,float(row["start"])),min(b,float(row["end"]))
        if label and hi>lo:
            events[lo].append((label,1))
            events[hi].append((label,-1))
    result=defaultdict(list)
    active=defaultdict(int)
    previous=None
    for t,changes in sorted(events.items()):
        labels=[k for k,n in active.items() if n>0]
        if previous is not None and t>previous and len(labels)==1:
            for x,y in observed:
                lo,hi=max(x,previous),min(y,t)
                if hi-lo>=.20:
                    spans=result[labels[0]]
                    if spans and abs(spans[-1][1]-lo)<1e-6:
                        spans[-1][1]=hi
                    else:
                        spans.append([lo,hi])
        for k,n in changes:
            active[k]+=n
        previous=t
    return result


def profiles(y,a,b,rows,timing,embedding):
    import numpy as np
    from media_evidence import SR,speaker_extractor
    observed=timing.get("observed_ranges",[]) if timing.get("timestamp_basis")=="decoded_audio_pts_grid" else []
    ranges=_exclusive(rows,observed,a,b)
    result={}
    if not ranges:
        return result
    engine=speaker_extractor(embedding)
    for label,spans in ranges.items():
        # A few disjoint 1.5–3-second samples reduce dependence on one word.
        # Concatenate only actual exclusive samples of the same local label.
        pieces=[]
        duration=0
        for lo,hi in spans:
            p=y[max(0,math.ceil((lo-a)*SR-1e-6)):min(len(y),math.floor((hi-a)*SR+1e-6))]
            if len(p) and np.sqrt(np.mean(p*p))>.003:
                pieces.append(np.asarray(p,dtype=np.float32))
                duration+=len(p)/SR
        if duration<1.5:
            continue
        signal=np.concatenate(pieces)
        n=min(4,max(1,int(duration/1.5)))
        vectors=[]
        for segment in np.array_split(signal,n):
            if len(segment)>SR*3:
                offset=(len(segment)-SR*3)//2
                segment=segment[offset:offset+SR*3]
            stream=engine.create_stream()
            stream.accept_waveform(SR,np.ascontiguousarray(segment,dtype=np.float32))
            stream.input_finished()
            if engine.is_ready(stream):
                v=_unit(engine.compute(stream))
                if v is not None:
                    vectors.append(v)
        if not vectors:
            continue
        mat=np.stack(vectors)
        consistency=float((mat@mat.T).min())
        # Inconsistent local clusters are unsafe identity anchors.
        if len(vectors)>1 and consistency<.55:
            continue
        v=_unit(mat.mean(axis=0))
        if v is not None:
            result[label]={"vector":v.tolist(),"samples":len(vectors),
                           "exclusive_seconds":round(duration,3),
                           "consistency":round(consistency,5)}
    return result


def _model_id(path):
    # Cache touches do not change model files. Use a content hash rather
    # than machine-specific paths as the embedding-space identity.
    p=Path(path)
    s=p.stat()
    return _hash_file(str(p.resolve()),s.st_size,s.st_mtime_ns)


from functools import lru_cache
@lru_cache(maxsize=8)
def _hash_file(path,size,mtime):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _prior(directory,folder,model):
    groups=defaultdict(list)
    paths=list((directory/"audio-window").glob("*/manifest.json"))
    # Bound retrieval; retain varied references rather than one global mean.
    paths.sort(key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for p in paths[:256]:
        if p.parent==folder or not cache._safe_chain(directory,p):
            continue
        try:
            d=vr.load_json(p)
            s=d.get("speakers",{}).get("continuity",{})
            if s.get("version")!=VERSION or s.get("model")!=model:
                continue
            for label,profile in s.get("profiles",{}).items():
                ident=profile.get("source_speaker_id")
                # Reuse only sufficiently supported, non-ambiguous anchors.
                if not ident or profile.get("status") not in ("new_candidate","linked_candidate"):
                    continue
                v=_unit(profile.get("vector"))
                if v is not None and len(groups[ident])<6:
                    groups[ident].append((v,p,profile))
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return groups


def associate(current,groups,scope):
    """Mutual one-to-one cosine matching; unresolved profiles stay local."""
    import numpy as np
    labels=list(current)
    ids=list(groups)
    matrix=np.full((len(labels),len(ids)),-1.,dtype=np.float32)
    for i,label in enumerate(labels):
        v=_unit(current[label]["vector"])
        for j,ident in enumerate(ids):
            compatible=[float(v@x[0]) for x in groups[ident] if x[0].shape==v.shape]
            if compatible:
                # A source identity can have several references. Prefer
                # repeated support, but keep a single reliable initial anchor.
                matrix[i,j]=float(np.median(compatible))
    result={}
    for i,label in enumerate(labels):
        profile=dict(current[label])
        ranked=sorted(range(len(ids)),key=lambda j:-float(matrix[i,j]))
        best=float(matrix[i,ranked[0]]) if ranked else -1.
        second=float(matrix[i,ranked[1]]) if len(ranked)>1 else -1.
        profile.update(status="unresolved",source_speaker_id=None,
                       candidates=[{"source_speaker_id":ids[j],"cosine":round(float(matrix[i,j]),5)}
                                   for j in ranked[:3] if matrix[i,j]>=NEW])
        if ranked:
            j=ranked[0]
            competing=max((float(matrix[k,j]) for k in range(len(labels)) if k!=i),default=-1.)
        else:
            competing=-1.
        if best>=MATCH and best-second>=MARGIN and best-competing>=MARGIN:
            profile.update(status="linked_candidate",source_speaker_id=ids[j],
                           cosine=round(best,5),margin=round(min(best-second,best-competing),5))
        elif best<NEW:
            ident="voice:"+hashlib.sha256((scope+":"+label).encode()).hexdigest()[:16]
            profile.update(status="new_candidate",source_speaker_id=ident)
        # Do not create separate source IDs from two highly similar clusters
        # within one window; the local diarizer may have over-segmented.
        if profile["status"]=="new_candidate":
            v=_unit(profile["vector"])
            if any(k!=label and float(v@_unit(other["vector"]))>=MATCH
                   for k,other in current.items()):
                profile.update(status="unresolved",source_speaker_id=None)
        result[label]=profile
    return result


def enrich(directory,folder,data,y,a,b,timing,embedding):
    model=_model_id(embedding)
    old=data.get("continuity")
    if old and old.get("version")==VERSION and old.get("model")==model:
        return data,False
    rows=[dict(r) for r in data.get("rows",[])]
    current=profiles(y,a,b,rows,timing,embedding)
    groups=_prior(directory,folder,model)
    mapped=associate(current,groups,directory.name+"/"+folder.name+"/"+model+
                     ":"+str(data.get("requested_speakers")))
    for row in rows:
        item=mapped.get(row["speaker"],{})
        row["source_speaker_id"]=item.get("source_speaker_id")
        row["speaker_continuity_status"]=item.get("status","insufficient_exclusive_speech")
        if "cosine" in item:
            row["speaker_continuity_cosine"]=item["cosine"]
        if item.get("candidates"):
            row["speaker_continuity_candidates"]=item["candidates"]
    for item in mapped.values():
        ident=item.get("source_speaker_id")
        if item["status"]=="linked_candidate":
            sources=sorted({str(p.relative_to(directory).as_posix()) for _,p,_ in groups[ident]})
            item["reference_manifests"]=sources
            for _,p,_ in groups[ident]:
                cache.touch(p)
    result={**data,"rows":rows,"continuity":{"version":VERSION,"model":model,
                "profiles":mapped,"status":"source_local_embedding_hypotheses"}}
    return result,True


def public(data):
    result={k:v for k,v in data.items() if k!="continuity"}
    info=data.get("continuity",{})
    result["continuity"]={**{k:v for k,v in info.items() if k!="profiles"},
                          "profiles":{label:{k:v for k,v in p.items() if k!="vector"}
                                      for label,p in info.get("profiles",{}).items()}}
    return result
