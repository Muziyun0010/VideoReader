"""Cross-shot appearance links for anonymous object tracks.

Reuse the selected-object SIFT/RANSAC reference matcher and masked crop
comparison. Keep track IDs distinct; a geometrically supported match is a
navigation candidate, not proof that two depicted things are the same.
"""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np

import cache_policy as cache
import video_reader as vr
from object_reid import _pixel_reference,_geometry_candidate,iou

MAX_REFERENCES=24


def save_reference(image,mask,path):
    from PIL import Image
    ys,xs=np.nonzero(mask)
    if not len(xs):
        return
    box=(int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)
    x0,y0,x1,y1=box
    rgb=np.asarray(image.convert("RGB"))[y0:y1,x0:x1].copy()
    alpha=mask[y0:y1,x0:x1].astype(np.uint8)*255
    rgba=np.concatenate([rgb,alpha[:,:,None]],axis=2)
    tmp=path.with_name(path.stem+".tmp.png")
    Image.fromarray(rgba,"RGBA").save(tmp)
    tmp.replace(path)


def _read_ref(directory,item):
    from PIL import Image
    p=Path(item.get("reference",""))
    if not p.is_absolute() or not cache._safe_chain(directory,p):
        return None
    with Image.open(p) as im:
        if im.mode!="RGBA" or max(im.size)>640 or min(im.size)<6:
            return None
        rgba=np.asarray(im).copy()
    mask=rgba[:,:,3]>127
    bgr=np.ascontiguousarray(rgba[:,:,:3][:,:,::-1])
    bgr[~mask]=127
    ref=_pixel_reference(bgr,mask)
    if ref is None:
        return None
    cache.touch(p)
    return ref,bgr,mask


def prior_objects(directory,start):
    """Retrieve bounded same-source history, never other media or people."""
    paths=list((directory/"visual").glob("*/manifest.json"))
    paths.sort(key=lambda p:p.stat().st_mtime_ns,reverse=True)
    result={}
    for path in paths[:96]:
        if not cache._safe_chain(directory,path):
            continue
        try:
            d=vr.load_json(path)
            if d.get("kind")!="objects" or d.get("end",math.inf)>start+1e-6:
                continue
            for obj in d.get("objects",[]):
                ident=obj.get("object_id")
                if ident and obj.get("reference") and obj.get("last_seen",math.inf)<start:
                    if ident not in result or obj["last_seen"]>result[ident]["last_seen"]:
                        result[ident]={**obj,"manifest":str(path)}
        except (ValueError,OSError,TypeError,KeyError):
            continue
    return sorted(result.values(),key=lambda x:-x["last_seen"])[:MAX_REFERENCES]


def _appearance(a,b):
    import cv2
    _,im,mask=a
    _,other,other_mask=b
    h,w=mask.shape
    oh,ow=other_mask.shape
    if abs(math.log((w/h)/(ow/oh)))>.30:
        return None
    size=(64,64)
    x=cv2.resize(im,size,interpolation=cv2.INTER_AREA).astype(np.float32)
    y=cv2.resize(other,size,interpolation=cv2.INTER_AREA).astype(np.float32)
    m=cv2.resize(mask.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
    n=cv2.resize(other_mask.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
    both=m&n
    overlap=np.count_nonzero(both)/max(1,np.count_nonzero(m|n))
    if overlap<.80 or not np.any(both):
        return None
    # Flat regions, even if identical in color, are not identity references.
    if min(float(x[both].std(axis=0).mean()),float(y[both].std(axis=0).mean()))<12:
        return None
    similarity=1-float(np.abs(x[both]-y[both]).mean())/255
    if similarity>=.95:
        return {"method":"masked_crop_agreement","score":round(similarity,5),
                "mask_iou":round(float(overlap),5)}
    return None


def _pair(old,new):
    direct=_appearance(old,new)
    if direct is not None:
        return direct
    ref,_,_=old
    target,image,mask=new
    found=_geometry_candidate(ref,image,0,(target["keypoints"],target["descriptors"]))
    if found is None or found["inliers"]<12 or found["reference_coverage"]<.18:
        return None
    ys,xs=np.nonzero(mask)
    box=(int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)
    overlap=iou(found["box"],box)
    if overlap<.65:
        return None
    return {"method":"sift_ransac_geometry","score":round(float(found["score"]),5),
            "inliers":found["inliers"],"reference_coverage":round(float(found["reference_coverage"]),5),
            "mask_box_iou":round(float(overlap),5)}


def link(directory,new,previous,visible_ids):
    """Mutual distinct matching between observed mask crops. Do not merge IDs."""
    refs={}
    for item in previous:
        ident=item["object_id"]
        if ident in visible_ids or ident in refs:
            continue
        try:
            ref=_read_ref(directory,item)
            if ref is not None:
                refs[ident]=(item,ref)
        except (ValueError,OSError,KeyError):
            continue
        if len(refs)>=MAX_REFERENCES:
            break
    matches={}
    for item in new:
        ident=item["object_id"]
        try:
            ref=_read_ref(directory,item)
        except (ValueError,OSError,KeyError):
            continue
        if ref is None:
            continue
        candidates=[]
        for old_id,(old,other) in refs.items():
            if old_id==ident or old.get("last_seen",math.inf)>=item["first_seen"]:
                continue
            found=_pair(other,ref)
            if found:
                candidates.append({"object_id":old_id,"reference_time":old.get("first_seen"),**found})
        if candidates:
            matches[ident]=candidates
    result={}
    for ident,candidates in matches.items():
        # Scores from distinct methods are not calibrated to each other.
        # A single plausible candidate must also have no competing new mask.
        unique=len(candidates)==1
        best=candidates[0] if unique else None
        mutual=unique and not any(other!=ident and any(c["object_id"]==best["object_id"] for c in cs)
                                  for other,cs in matches.items())
        result[ident]={"status":"linked_candidate" if mutual else "ambiguous",
                       "candidates":candidates[:4]}
        if mutual:
            result[ident]["related_object_id"]=best["object_id"]
            p=refs[best["object_id"]][0].get("manifest")
            if p:
                cache.touch(Path(p))
    return result
