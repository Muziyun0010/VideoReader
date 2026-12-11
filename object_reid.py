"""Reference-based object reacquisition with the already loaded SAM2 image encoder.

The reference-mask similarity approach is inspired by PerSAM (ICLR 2024).
This adapter uses standard normalized template correlation and OpenCV SIFT
geometry; it is not an implementation of the full PerSAM algorithm or a
trained identity classifier. Only explicitly prompted masks become anchors.
"""
from __future__ import annotations

import math
import numpy as np


def iou(a,b):
    x0,y0=max(a[0],b[0]),max(a[1],b[1])
    x1,y1=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,x1-x0)*max(0,y1-y0)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0


def _masked_features(features,mask):
    import torch
    import torch.nn.functional as F
    h,w=features.shape[-2:]
    support=F.interpolate(torch.as_tensor(mask.copy(),device=features.device,
                 dtype=torch.float32)[None,None],size=(h,w),mode="area")
    valid=support[0,0]>.2
    if not bool(valid.any()):
        return None
    ys,xs=torch.where(valid)
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    weights=support[:,:,y0:y1,x0:x1]
    template=features[:,:,y0:y1,x0:x1]
    pooled=F.normalize((template*weights).sum(dim=(2,3)),dim=1)[0]
    return template,weights,pooled


def _pixel_reference(bgr,mask):
    import cv2
    ys,xs=np.nonzero(mask)
    if len(xs)<16:
        return None
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
    crop=bgr[y0:y1,x0:x1].copy()
    weights=mask[y0:y1,x0:x1].astype(np.uint8)*255
    if min(crop.shape[:2])<6:
        return None
    # Only foreground pixels vote. Keep local features for geometrically
    # verified matches under translation, scale and in-plane rotation.
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    kp,desc=cv2.SIFT_create(nfeatures=400).detectAndCompute(gray,weights)
    return {"image":crop,"mask":weights,"keypoints":kp,"descriptors":desc}


def _pixel_candidates(ref,bgr,anchor):
    import cv2
    image,mask=ref["image"],ref["mask"]
    h,w=bgr.shape[:2]
    candidates=[]
    for scale in (.5,.75,1.,1.25,1.5,2.):
        tw,th=round(image.shape[1]*scale),round(image.shape[0]*scale)
        if min(tw,th)<6 or tw>w or th>h:
            continue
        im=cv2.resize(image,(tw,th),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        m=cv2.resize(mask,(tw,th),interpolation=cv2.INTER_NEAREST)
        if not np.any(m):
            continue
        # Squared difference is sensitive to exact foreground appearance;
        # unlike raw cosine on RGB it does not reward nearly all gray patches.
        error=cv2.matchTemplate(bgr,im,cv2.TM_SQDIFF_NORMED,mask=m)
        error=np.nan_to_num(error,nan=1.,posinf=1.,neginf=1.)
        for _ in range(4):
            low,_,loc,_=cv2.minMaxLoc(error)
            if low>=1:
                break
            x,y=loc
            box=(x,y,x+tw,y+th)
            candidates.append({"box":box,"score":float(np.clip(1-low,-1,1)),"method":"masked_template","anchor":anchor})
            error[max(0,y-th//2):min(error.shape[0],y+th//2+1),
                  max(0,x-tw//2):min(error.shape[1],x+tw//2+1)]=1
    return candidates


def _geometry_candidate(ref,bgr,anchor,target_features=None):
    import cv2
    desc=ref["descriptors"]
    if desc is None or len(desc)<8:
        return None
    if target_features is None:
        kp,other=cv2.SIFT_create(nfeatures=1200).detectAndCompute(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),None)
    else:
        kp,other=target_features
    if other is None or len(other)<8:
        return None
    matches=cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc,other,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance]
    if len(good)<8:
        return None
    a=np.float32([ref["keypoints"][m.queryIdx].pt for m in good])
    b=np.float32([kp[m.trainIdx].pt for m in good])
    matrix,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=2.5)
    if matrix is None or inliers is None:
        return None
    valid=inliers.ravel().astype(bool)
    count=int(valid.sum())
    rh,rw=ref["image"].shape[:2]
    coverage=float(cv2.contourArea(cv2.convexHull(a[valid]))) / (rh*rw) if count>=3 else 0
    scale=math.hypot(matrix[0,0],matrix[1,0])
    if count<8 or count/len(good)<.65 or coverage<.12 or not .35<=scale<=3:
        return None
    corners=cv2.transform(np.float32([[[0,0],[rw,0],[rw,rh],[0,rh]]]),matrix)[0]
    h,w=bgr.shape[:2]
    box=(max(0,int(np.floor(corners[:,0].min()))),max(0,int(np.floor(corners[:,1].min()))),
         min(w,int(np.ceil(corners[:,0].max()))),min(h,int(np.ceil(corners[:,1].max()))))
    if min(box[2]-box[0],box[3]-box[1])<6:
        return None
    return {"box":box,"score":count/len(good),"method":"sift_ransac","anchor":anchor,
            "inliers":count,"reference_coverage":coverage}


def _feature_candidates(ref,features,shape,anchor):
    import torch
    import torch.nn.functional as F
    template,weights,_=ref
    gh,gw=features.shape[-2:]
    h,w=shape
    candidates=[]
    for scale in (.5,.75,1.,1.25,1.5,2.):
        th=max(2,round(template.shape[2]*scale))
        tw=max(2,round(template.shape[3]*scale))
        if th>gh or tw>gw:
            continue
        kernel=F.normalize(F.interpolate(template,(th,tw),mode="bilinear",align_corners=False),dim=1)
        support=F.interpolate(weights,(th,tw),mode="bilinear",align_corners=False)
        kernel=(kernel*support)/support.sum().clamp_min(1e-6)
        scores=F.conv2d(features,kernel)[0,0].detach().cpu().numpy().copy()
        for _ in range(4):
            y,x=np.unravel_index(np.argmax(scores),scores.shape)
            score=float(scores[y,x])
            if score<-1:
                break
            box=(int(x*w/gw),int(y*h/gh),math.ceil((x+tw)*w/gw),math.ceil((y+th)*h/gh))
            candidates.append({"box":box,"score":score,"method":"sam2_feature_correlation","anchor":anchor})
            scores[max(0,y-th//2):min(scores.shape[0],y+th//2+1),
                   max(0,x-tw//2):min(scores.shape[1],x+tw//2+1)]=-2
    return candidates


def distinct(candidates):
    kept=[]
    for c in sorted(candidates,key=lambda x:x["score"],reverse=True):
        if all(iou(c["box"],other["box"])<.25 for other in kept):
            kept.append(c)
        if len(kept)>=5:
            break
    return kept


class ReferenceMatcher:
    """A small, fixed gallery, independent of the drifting video session."""
    def __init__(self,engine):
        self.engine=engine
        self.anchors=[]

    def add(self,bgr,mask,time):
        feature=_masked_features(self._observed_features(bgr),mask)
        pixel=_pixel_reference(bgr,mask)
        if feature is None or pixel is None:
            return False
        self.anchors.append({"feature":feature,"pixel":pixel,"time":time})
        if len(self.anchors)>4:
            self.anchors.pop(1)  # always keep the initial trusted reference
        return True

    def _observed_features(self,bgr):
        try:
            return self.engine.features()
        except ValueError:
            return self.engine.features(bgr)

    def appearance(self,bgr,mask):
        """Cheap drift check from the just-observed frame's encoder cache."""
        import torch
        data=_masked_features(self._observed_features(bgr),mask)
        if data is None or not self.anchors:
            return None
        return max(float(torch.dot(data[2],a["feature"][2]).detach().cpu()) for a in self.anchors)

    def locate(self,bgr):
        if not self.anchors:
            return {"status":"no_reference","candidates":[]}
        # Fast path for unchanged objects, including UI, diagrams, game sprites.
        # Each matching method has its own score scale; never compare them directly.
        pixel=[]
        for i,a in enumerate(self.anchors):
            pixel.extend(_pixel_candidates(a["pixel"],bgr,i))
        ranked=distinct(pixel)
        if ranked and ranked[0]["score"]>=.94:
            margin=ranked[0]["score"]-(ranked[1]["score"] if len(ranked)>1 else 0.)
            if margin>=.025:
                return {"status":"candidate","method":"masked_template","margin":margin,
                        "best":ranked[0],"candidates":ranked[:3]}
            # Identical visual copies are genuinely ambiguous. Do not force a match.
            if len(ranked)>1 and ranked[1]["score"]>=.94:
                return {"status":"ambiguous","method":"masked_template","margin":margin,
                        "candidates":ranked[:3]}
        geometric=[]
        for i,a in enumerate(self.anchors):
            g=_geometry_candidate(a["pixel"],bgr,i)
            if g:
                geometric.append(g)
        ranked=distinct(geometric)
        if len(ranked)==1:
            return {"status":"candidate","method":"sift_ransac","margin":None,
                    "best":ranked[0],"candidates":ranked}
        features=self.engine.features(bgr)
        ranked=distinct([c for i,a in enumerate(self.anchors)
                         for c in _feature_candidates(a["feature"],features,bgr.shape[:2],i)])
        if not ranked:
            return {"status":"no_match","candidates":[]}
        margin=ranked[0]["score"]-(ranked[1]["score"] if len(ranked)>1 else -1.)
        good=ranked[0]["score"]>=.74 and margin>=.035
        return {"status":"candidate" if good else "ambiguous" if ranked[0]["score"]>=.74 else "no_match",
                "method":"sam2_feature_correlation","margin":margin,
                **({"best":ranked[0]} if good else {}),"candidates":ranked[:3]}

    def verify(self,bgr,mask,candidate):
        import torch
        data=_masked_features(self._observed_features(bgr),mask)
        if data is None:
            return {"accepted":False,"reason":"empty_mask"}
        ys,xs=np.nonzero(mask)
        actual=(int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)
        overlap=iou(actual,candidate["box"])
        ref=self.anchors[candidate["anchor"]]
        appearance=float(torch.dot(data[2],ref["feature"][2]).detach().cpu())
        # The retrieval score establishes an independent candidate location.
        # The new segmentation must also agree in position and foreground features.
        return {"accepted":bool(overlap>=.30 and appearance>=.68),
                "mask_box_iou":round(overlap,5),"appearance_cosine":round(appearance,5),
                "reference_time":ref["time"]}

    def reacquire(self,bgr):
        """Locate globally, segment the proposal, and independently check its mask.

        A rejected proposal never becomes a reference or a resumed track.
        """
        result=self.locate(bgr)
        mask,score=None,None
        if result["status"]=="candidate":
            best=result["best"]
            mask,score=self.engine.observe(bgr,best["box"])
            verification=self.verify(bgr,mask,best) if score>0 else {
                "accepted":False,"reason":"no_foreground"}
            result["verification"]=verification
            result["status"]="accepted" if verification["accepted"] else "rejected"
            if not verification["accepted"]:
                mask,score=None,None
        h,w=bgr.shape[:2]
        def export(c):
            x0,y0,x1,y1=c["box"]
            return {"roi":[round(x0/w,6),round(y0/h,6),
                           round((x1-x0)/w,6),round((y1-y0)/h,6)],
                    **{k:v for k,v in c.items() if k not in ("box","anchor")},
                    "reference_time":self.anchors[c["anchor"]]["time"]}
        result["candidates"]=[export(c) for c in result.get("candidates",[])]
        if result.get("best"):
            result["best"]=export(result["best"])
        return mask,score,result
