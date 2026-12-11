"""Optional local semantic retrieval and temporal evidence associations.

Text/image similarity scores remain separate because their embedding spaces
are different. Only retained, actual evidence is indexed; no media is acquired.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

import cache_policy as cache
from model_runtime import POOL,file_identity,GIB

BASE=Path(__file__).resolve().parent/"models"
TEXT_LIMIT=4096
IMAGE_LIMIT=256
TEXT_KINDS=("speech","ocr","sound")
IMAGE_KINDS=("frame","crop","object")


def _roots():
    yield BASE
    for p in os.environ.get("VIDEO_READER_MODEL_DIRS","").split(os.pathsep):
        if p:
            yield Path(p).expanduser()


def _configured(name,env):
    value=os.environ.get(env)
    if not value:
        p=BASE.parent/"video_reader.local.json"
        if p.is_file():
            try:
                value=json.loads(p.read_text(encoding="utf-8")).get(name)
            except (OSError,ValueError):
                pass
    return Path(value).expanduser() if isinstance(value,str) and value else None


def text_model_path():
    configured=_configured("text_embedding_model","VIDEO_READER_TEXT_EMBEDDING_MODEL")
    roots=[configured] if configured else [r/"multilingual-e5-small" for r in _roots()]
    for root in roots:
        if root and (root/"tokenizer.json").is_file():
            for model in (root/"onnx"/"model_quantized.onnx",root/"model_quantized.onnx"):
                if model.is_file():
                    return root.resolve(),model.resolve()
    return None


def image_model_path():
    configured=_configured("image_embedding_model","VIDEO_READER_IMAGE_EMBEDDING_MODEL")
    roots=[configured] if configured else [r/n for r in _roots() for n in ("CLIPSeg","clipseg")]
    for root in roots:
        if root and all((root/n).is_file() for n in ("config.json","pytorch_model.bin",
                  "preprocessor_config.json","vocab.json","merges.txt","tokenizer_config.json")):
            try:
                config=json.loads((root/"config.json").read_text(encoding="utf-8"))
                if config.get("model_type")=="clipseg":
                    return root.resolve()
            except (OSError,ValueError):
                pass
    return None


def available():
    t=text_model_path()
    v=image_model_path()
    from audio_semantics import model_path
    a=model_path()
    return {"text":str(t[0]) if t else None,"image":str(v) if v else None,"audio":str(a) if a else None}


def _normalized(x):
    import numpy as np
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Invalid embedding matrix.")
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(norm<1e-10):
        raise ValueError("Empty embedding.")
    return x/norm


def _model_key(name,identity):
    return name+":"+hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


class E5:
    def __init__(self,root,path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer=Tokenizer.from_file(str(root/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>") or 0,
                                      pad_token="<pad>")
        options=ort.SessionOptions()
        options.intra_op_num_threads=min(4,os.cpu_count() or 1)
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        self.inputs={v.name for v in self.session.get_inputs()}

    def encode(self,texts,query=False):
        import numpy as np
        prefix="query: " if query else "passage: "
        output=[]
        for i in range(0,len(texts),24):
            tokens=self.tokenizer.encode_batch([prefix+t for t in texts[i:i+24]])
            ids=np.array([t.ids for t in tokens],dtype=np.int64)
            mask=np.array([t.attention_mask for t in tokens],dtype=np.int64)
            inputs={"input_ids":ids,"attention_mask":mask,
                    "token_type_ids":np.array([t.type_ids for t in tokens],dtype=np.int64)}
            if not self.inputs.issubset(inputs):
                raise ValueError("Unexpected text encoder input schema.")
            hidden=self.session.run(None,{k:v for k,v in inputs.items() if k in self.inputs})[0]
            if hidden.ndim!=3 or hidden.shape[:2]!=mask.shape:
                raise ValueError("Expected E5 token hidden states.")
            pooled=(hidden*mask[:,:,None]).sum(axis=1)/np.maximum(mask.sum(axis=1,keepdims=True),1)
            output.append(_normalized(pooled))
        return np.concatenate(output,axis=0)


def _text_encoder(paths):
    root,path=paths
    identity=file_identity(path,root/"tokenizer.json")
    key=_model_key("multilingual-e5-small-int8",identity)
    encoder=POOL.get("semantic-text",(identity,),"cpu",lambda:E5(root,path),
                     estimated=sum(v[1] for v in identity)*2)
    return key,encoder


class ClipBackbone:
    def __init__(self,root,device):
        import torch
        from transformers import CLIPSegConfig,CLIPSegModel,CLIPSegProcessor
        self.device=device
        self.processor=CLIPSegProcessor.from_pretrained(str(root),local_files_only=True,use_fast=False)
        cfg=CLIPSegConfig.from_pretrained(str(root),local_files_only=True)
        model=CLIPSegModel(cfg)
        raw=torch.load(str(root/"pytorch_model.bin"),map_location="cpu",weights_only=True)
        state={k[5:]:v for k,v in raw.items() if k.startswith("clip.") and not k.endswith(".position_ids")}
        result=model.load_state_dict(state,strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError("CLIPSeg backbone weights do not match the installed model architecture: "+
                             str((result.missing_keys[:4],result.unexpected_keys[:4])))
        del state,raw
        self.model=model.eval().to(device)

    def text(self,q):
        import torch
        inputs=self.processor.tokenizer([q],padding=True,truncation=True,max_length=77,return_tensors="pt")
        inputs={k:v.to(self.device) for k,v in inputs.items() if k in ("input_ids","attention_mask")}
        with torch.inference_mode():
            values=self.model.get_text_features(**inputs).pooler_output
        return _normalized(values.float().cpu().numpy())

    def images(self,raws):
        import torch
        from PIL import Image
        import numpy as np
        rows=[]
        for i in range(0,len(raws),8):
            images=[]
            for raw in raws[i:i+8]:
                with Image.open(io.BytesIO(raw)) as im:
                    images.append(im.convert("RGB"))
            inputs=self.processor(images=images,return_tensors="pt")
            with torch.inference_mode():
                values=self.model.get_image_features(pixel_values=inputs["pixel_values"].to(self.device)).pooler_output
            rows.append(_normalized(values.float().cpu().numpy()))
        return np.concatenate(rows,axis=0)


def _image_encoder(root):
    import torch
    identity=file_identity(*(root/n for n in ("pytorch_model.bin","config.json",
               "preprocessor_config.json","vocab.json","merges.txt","tokenizer_config.json")))
    key=_model_key("clipseg-backbone-fp32",identity)
    devices=("cuda","cpu") if torch.cuda.is_available() else ("cpu",)
    for device in devices:
        try:
            encoder=POOL.get("semantic-image",(identity,device),device,lambda:ClipBackbone(root,device),
                             estimated=sum(v[1] for v in identity)*2,workspace=GIB)
            return key,encoder
        except Exception:
            if device=="cpu":
                raise
            POOL.discard("semantic-image","cuda")


def _cached_vectors(db,model,items,encode):
    """Content-addressed vectors, shared among repeated utterances and assets."""
    import numpy as np
    # items are (content hash, text or image bytes), in stable order.
    known={}
    for i in range(0,len(items),500):
        keys=[k for k,_ in items[i:i+500]]
        sql="SELECT content,vector FROM semantic_vector WHERE model=? AND content IN ("+",".join("?" for _ in keys)+")"
        for key,blob in db.execute(sql,[model,*keys]):
            v=np.frombuffer(blob,dtype="<f4")
            if len(v) and np.isfinite(v).all():
                known[key]=v
    missing=[(k,x) for k,x in items if k not in known]
    for i in range(0,len(missing),48):
        batch=missing[i:i+48]
        values=encode([x for _,x in batch])
        if len(values)!=len(batch):
            raise ValueError("Embedding batch count mismatch.")
        with db:
            db.executemany("INSERT OR REPLACE INTO semantic_vector(model,content,vector) VALUES(?,?,?)",
                           [(model,k,v.astype("<f4").tobytes()) for (k,_),v in zip(batch,values)])
        known.update((k,v) for (k,_),v in zip(batch,values))
    # Disposable cache, bounded even when a source's analyses are replaced.
    with db:
        db.execute("DELETE FROM semantic_vector WHERE rowid IN (SELECT rowid FROM semantic_vector ORDER BY rowid DESC LIMIT -1 OFFSET 12000)")
    return np.stack([known[k] for k,_ in items]),len(missing)


def _rows(db,start,end,kinds):
    if not kinds:
        return []
    sql=("SELECT min(id) AS id,identity,kind,start,end,text,data,group_concat(artifact,char(10)) AS sources "
         "FROM observation WHERE end>=? AND start<=? AND kind IN ("+
         ",".join("?" for _ in kinds)+") GROUP BY identity ORDER BY start,end,id")
    return db.execute(sql,[start,end,*kinds]).fetchall()


def _bounded(items,limit):
    if len(items)<=limit:
        return items
    # Spread work across the source rather than only indexing its beginning.
    return [items[round(i*(len(items)-1)/(limit-1))] for i in range(limit)]


def _asset(directory,data):
    rel=data.get("asset")
    if isinstance(rel,str):
        p=directory/rel
        if cache._safe_chain(directory,p):
            return p
    return None


def _brief(row,directory):
    data=json.loads(row["data"])
    asset=_asset(directory,data)
    if asset:
        cache.touch(asset)
    sources=sorted(set(row["sources"].split("\n")))
    for s in sources:
        cache.touch(directory/s)
    payload={k:data[k] for k in ("score","score_scope","timestamp_basis","measurement","roi",
                 "coordinate_space","peak_time","source_stem","estimated_source","speaker_scope",
                 "identity_basis","needs_reconfirmation","motion_fraction",
                 "audio_timestamp_basis","intersects_missing_audio",
                 "object_id","series","proposal_score","observation_roi","status",
                 "source_speaker_id","speaker_continuity_status","speaker_continuity_cosine","appearance_link") if k in data}
    return {"id":row["identity"],"kind":row["kind"],"start":row["start"],"end":row["end"],
            **({"text":row["text"]} if row["text"] else {}),**payload,
            **({"asset":str(asset)} if asset else {}),
            "sources":sources}


def _rank(groups,scores,directory,method,exclude,limit=8):
    import numpy as np
    results=[]
    # One representative occurrence of each matching content per result;
    # other occurrences are reported without multiplying repeated text.
    for idx in np.argsort(-scores,kind="stable"):
        candidates=groups[int(idx)]
        usable=[r for r in candidates if r["identity"] not in exclude]
        if not usable:
            continue
        row=usable[0]
        item=_brief(row,directory)
        item["match"]={"method":method,"cosine":round(float(scores[idx]),6),
                       "occurrences":len(candidates)}
        if len(candidates)>1:
            item["other_occurrences"]=[{"id":r["identity"],"start":r["start"],"end":r["end"]}
                                        for r in candidates if r["identity"]!=row["identity"]][:8]
        results.append(item)
        if len(results)>=limit:
            break
    return results


def search(db,directory,start,end,q,kind,exclude):
    """Hybrid augmentation; exact results in the caller remain unchanged."""
    result={"text_matches":[],"image_matches":[],"coverage":{},"warnings":[]}
    # Internal evidence keys are exact labels, not natural-language requests.
    if not q or re.fullmatch(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|[0-9a-f]{12}:\d{4,}|voice:[0-9a-f]{16}",q):
        return result
    text_kinds=TEXT_KINDS if kind is None else (kind,) if kind in TEXT_KINDS else ()
    if text_kinds:
        grouped=defaultdict(list)
        for r in _rows(db,start,end,text_kinds):
            t=r["text"].strip()
            if t:
                grouped[t].append(r)
        terms=list(grouped)
        paths=text_model_path()
        coverage=result["coverage"]["text"]={"eligible_texts":len(terms),"scored_texts":0}
        if terms and not paths:
            result["warnings"].append("No local multilingual text encoder; literal search is still available.")
        elif terms:
            try:
                import numpy as np
                chosen=_bounded(terms,TEXT_LIMIT)
                model,encoder=_text_encoder(paths)
                items=[(hashlib.sha256(t.encode()).hexdigest(),t) for t in chosen]
                matrix,new=_cached_vectors(db,model,items,encoder.encode)
                query=encoder.encode([q],query=True)[0]
                scores=matrix@query
                result["text_matches"]=_rank([grouped[t] for t in chosen],scores,directory,
                                               "multilingual-e5-small",exclude)
                coverage.update(scored_texts=len(chosen),new_embeddings=new,model=model,
                                complete=len(chosen)==len(terms))
            except Exception as exc:
                result["warnings"].append("Text semantic search unavailable: "+str(exc)[:300])
    image_kinds=IMAGE_KINDS if kind is None else (kind,) if kind in IMAGE_KINDS else ()
    if image_kinds:
        # The installed CLIP backbone is English-trained. The calling agent
        # can use an English visual description; don't silently translate text.
        if not q.isascii():
            result["coverage"]["image"]={"status":"english_visual_query_required"}
        else:
            grouped=defaultdict(list)
            for r in _rows(db,start,end,image_kinds):
                p=_asset(directory,json.loads(r["data"]))
                if p:
                    grouped[p].append(r)
            files=list(grouped)
            coverage=result["coverage"]["image"]={"eligible_assets":len(files),"scored_assets":0}
            path=image_model_path()
            if files and not path:
                result["warnings"].append("No local compatible CLIP image encoder; frame search unavailable.")
            elif files:
                try:
                    import numpy as np
                    chosen=_bounded(files,IMAGE_LIMIT)
                    contents={}
                    byhash=defaultdict(list)
                    for p in chosen:
                        raw=p.read_bytes()
                        h=hashlib.sha256(raw).hexdigest()
                        contents.setdefault(h,raw)
                        byhash[h].extend(grouped[p])
                    model,encoder=_image_encoder(path)
                    matrix,new=_cached_vectors(db,model,list(contents.items()),encoder.images)
                    scores=matrix@encoder.text(q)[0]
                    result["image_matches"]=_rank(list(byhash.values()),scores,directory,
                                                    "clipseg-image-text",exclude)
                    coverage.update(scored_assets=len(chosen),unique_images=len(contents),
                                    new_embeddings=new,model=model,complete=len(chosen)==len(files))
                except Exception as exc:
                    result["warnings"].append("Image semantic search unavailable: "+str(exc)[:300])
    return result


def associate(db,directory,anchors,start,end):
    """Locate nearby observations on the same nominal source clock."""
    result=[]
    kinds=("speech","speaker","frame","crop","object","ocr","scene","motion","track","sound","acoustic")
    for anchor in anchors[:5]:
        a,b=max(start,anchor["start"]),min(end,anchor["end"])
        if b<a:
            continue
        peak=anchor.get("peak_time")
        t=min(b,max(a,float(peak))) if isinstance(peak,(int,float)) and math.isfinite(peak) else (a+b)/2
        # Bound context of long classifier/scene windows to their center.
        lo=max(start,t-3,a-1)
        hi=min(end,t+3,b+1)
        if hi<lo:
            continue
        rows=_rows(db,lo,hi,kinds)
        groups=defaultdict(list)
        for row in rows:
            if row["identity"]==anchor["id"] or row["kind"]==anchor["kind"]:
                continue
            data=json.loads(row["data"])
            # Ignore routine envelope measurements; keep actual change and
            # word-level evidence instead.
            if row["kind"]=="acoustic" and data.get("measurement") not in ("level_peak_spectral_change","word_prosody","vad_gap"):
                continue
            if row["kind"] in IMAGE_KINDS and not _asset(directory,data):
                continue
            x,y=row["start"],row["end"]
            gap=max(0.,x-b,a-y)
            dist=max(0.,x-t,t-y)
            broad=row["kind"]=="sound" and data.get("score_scope")=="clip_classification" or row["kind"]=="scene" and y>x
            order=(gap,dist,broad,abs((x+y)/2-t),-float(data.get("score") or 0))
            groups[row["kind"]].append((order,row,broad))
        links=[]
        for k,values in groups.items():
            values.sort(key=lambda x:x[0])
            # One item per evidence kind, preserving different modalities.
            _,row,broad=values[0]
            x,y=row["start"],row["end"]
            relation="before" if y<a else "after" if x>b else "within_or_overlaps"
            links.append({**_brief(row,directory),"relation":relation,
                          "gap_seconds":round(max(0.,x-b,a-y),6),
                          "overlap_seconds":round(max(0.,min(b,y)-max(a,x)),6),
                          "timing_basis":"classifier_or_shot_context" if broad else "nominal_source_time"})
        if links:
            result.append({"anchor_id":anchor["id"],"anchor_kind":anchor["kind"],
                           "anchor_start":a,"anchor_end":b,"context":[lo,hi],
                           "related":sorted(links,key=lambda x:(x["gap_seconds"],x["kind"]))})
    return result
