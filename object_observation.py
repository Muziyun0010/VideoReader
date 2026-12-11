"""Automatic mask discovery and multi-object tracking with upstream SAM2.

Uses the existing SAM2 checkpoint through Transformers' mask-generation
pipeline and video inference session. No external application or extra
detector dependency is needed. Object IDs identify track hypotheses, not
semantic classes or verified identities across cuts.
"""
from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path

import numpy as np

import cache_policy as cache
import frame_decode as decoder
import motion_evidence as visual
import sam_tracking as sam
import video_reader as vr

VERSION="sam2-auto-objects-v4"
# Safety ceiling, not an allocation or the ordinary number of tracks.
MAX_OBJECTS=64
STEP=.20
MAX_TRACK_FRAMES=192


def _capacity(device,duration):
    """A conservative resource estimate; actual sessions grow with proposals."""
    from model_runtime import gpu_memory,host_available,GIB
    memory=gpu_memory() if device=="cuda" else None
    host=host_available()
    # SAM2 retains inference state on the host. Longer pages need more
    # memory per active mask. These are planning estimates, not guarantees.
    frames=max(1,min(MAX_TRACK_FRAMES,math.ceil(duration*30)))
    per_host=64*1024**2+frames*2*1024**2
    host_limit=max(1,int(max(0,host-2*GIB)//per_host)) if host is not None else 16
    if device=="cuda":
        per_gpu=160*1024**2
        device_limit=max(1,int(max(0,memory[0]-2*GIB)//per_gpu)) if memory else 16
    else:
        device_limit=32
    available=min(MAX_OBJECTS,host_limit,device_limit)
    # Discrete tiers avoid making cache keys fluctuate with every tiny
    # change in another process's memory use.
    limit=max(n for n in (1,2,4,8,16,32,64) if n<=available)
    return limit,{"host_available_bytes":host,"gpu_free_bytes":memory[0] if memory else None,
                  "estimated_frames":frames,"host_limit":host_limit,"device_limit":device_limit,
                  "safety_ceiling":MAX_OBJECTS,"resource_limit":limit}


def _new_candidates(candidates,visible):
    accepted=[]
    masks=[x[0] for x in visible.values()]
    for mask,score in candidates:
        if not _redundant(mask,masks):
            accepted.append((mask,score))
            masks.append(mask)
    return accepted


def _tracking_plan(media,start,end,roi):
    """Native-frame evidence for short/fast motion, sparse updates when still."""
    from continuous_observation import _image_probe,_difference
    point=start==end
    dense=not point and end-start<=2.000001
    stats={}
    selected=[]
    previous=reference=None
    previous_info=None
    next_start=None

    def add(info):
        nonlocal next_start
        if selected and selected[-1]["presentation_time"]==info["presentation_time"]:
            return True
        if len(selected)>=MAX_TRACK_FRAMES:
            # Float rounding must not exclude the first unprocessed PTS on
            # the following page.
            next_start=math.nextafter(info["actual_time"],-math.inf)
            return False
        selected.append(info)
        return True

    with closing(decoder.iter_native(media,start,None if point else end,stats)) as seq:
        for frame,info in seq:
            probe=_image_probe(frame,roi)
            if previous is None:
                add(info)
                reference=probe
            else:
                adjacent=_difference(previous,probe)
                cumulative=_difference(reference,probe)
                fast=adjacent[0]>=.008 or adjacent[1]>=.035
                changed=cumulative[0]>=.012 or cumulative[1]>=.05
                due=info["actual_time"]-selected[-1]["actual_time"]>=STEP-1e-8
                # Preserve the frame immediately before sudden motion.
                if fast and not dense and not add(previous_info):
                    break
                if dense or fast or changed or due:
                    if not add(info):
                        break
                    reference=probe
            previous,previous_info=probe,info
            if point:
                break
    if next_start is None and previous_info is not None:
        add(previous_info)
    times=[r["actual_time"] for r in selected]
    return selected,next_start,{
        "mode":"native_frames" if dense or point else "adaptive_native_frames",
        "native_scan":stats,"planned_frames":len(times),
        "max_tracked_gap_seconds":max((b-a for a,b in zip(times,times[1:])),default=0.),
        "all_scanned_frames_selected":next_start is None and len(times)==stats["decoded_frames"],
        "frame_budget":MAX_TRACK_FRAMES}


def _contact_candidates(observed):
    """Overlapping display boxes are a cue to review continuity, not a swap."""
    for i,a in enumerate(observed):
        x,y,w,h=a["roi"]
        for b in observed[i+1:]:
            u,v,p,q=b["roi"]
            intersection=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
            if intersection/max(1e-9,min(w*h,p*q))>=.25:
                a.setdefault("contact_candidates",[]).append(b["object_id"])
                b.setdefault("contact_candidates",[]).append(a["object_id"])


def _generator(path,device):
    from model_runtime import POOL,GIB
    identity=tuple(sam.identity(path))
    def load():
        from transformers import Sam2Model,Sam2Processor,pipeline
        model,report=Sam2Model.from_pretrained(str(path),local_files_only=True,
                     use_safetensors=True,output_loading_info=True)
        if report["missing_keys"] or report["mismatched_keys"]:
            raise vr.VideoError("The local SAM2 checkpoint is not compatible with automatic mask generation.")
        processor=Sam2Processor.from_pretrained(str(path),local_files_only=True)
        return pipeline("mask-generation",model=model.eval(),
                        image_processor=processor.image_processor,device=device)
    return POOL.get("sam2-auto-mask",(str(path),identity,device),device,load,
                    estimated=sum(s for _,s,_ in identity)*2,workspace=GIB)


def discover(image,generator):
    """Use upstream point-grid sampling, mask filtering and NMS."""
    result=generator(image,points_per_crop=12,points_per_batch=16,
                     pred_iou_thresh=.80,stability_score_thresh=.90,
                     output_bboxes_mask=True)
    area=image.width*image.height
    proposals=[]
    for mask,score in zip(result["masks"],result["scores"]):
        mask=np.asarray(mask,dtype=bool).squeeze()
        if mask.shape!=(image.height,image.width):
            raise vr.VideoError("Automatic mask dimensions disagree with the observed image.")
        size=int(mask.sum())
        # A segmentation proposal can be a part or background surface.
        # Exclude degenerate, tiny and nearly full-frame masks.
        if not max(16,area*.001)<=size<=area*.75:
            continue
        proposals.append((mask,float(score)))
    return sorted(proposals,key=lambda item:-item[1])


def _redundant(mask,others):
    """Suppress duplicate proposals, not assign identities."""
    for other in others:
        overlap=int(np.count_nonzero(mask&other))
        if overlap and overlap/max(1,np.count_nonzero(mask|other))>=.55:
            return True
    return False


class MultiTracker(sam.StreamingSAM2):
    """Native multi-object streaming with dynamically added mask prompts."""
    def __init__(self,path,device):
        super().__init__(path,device)
        self.reset()

    def reset(self):
        import torch
        self.session=self.processor.init_video_session(
            inference_device=self.device,inference_state_device="cpu",
            video_storage_device="cpu",processing_device="cpu",
            dtype=getattr(torch,self.dtype))
        self.index=0

    def _outputs(self,output,shape):
        h,w=shape
        logits=self.processor.post_process_masks(
            [output.pred_masks.float()],original_sizes=[[h,w]],binarize=False)[0]
        masks=(logits.reshape(-1,h,w)>0).detach().cpu().numpy()
        scores=output.object_score_logits.float().detach().cpu().reshape(-1).numpy()
        rows={}
        for ident,mask,score in zip(output.object_ids,masks,scores):
            score=float(score)
            if math.isfinite(score) and score>0 and np.count_nonzero(mask)>=16:
                rows[int(ident)]=(mask,score)
        return rows

    def step(self,image,seeds=None):
        import torch
        bgr=np.ascontiguousarray(np.asarray(image.convert("RGB"))[:,:,::-1])
        with torch.inference_mode():
            if seeds:
                self.processor.add_inputs_to_inference_session(
                    self.session,frame_idx=self.index,obj_ids=list(seeds),
                    input_masks=list(seeds.values()))
            if not self.session.get_obj_num():
                return {}
            output=self.model(inference_session=self.session,frame_idx=self.index,
                              frame=self._pixels(bgr)[0])
            self.index+=1
            return self._outputs(output,bgr.shape[:2])

    def add_current(self,seeds,shape):
        import torch
        if not seeds:
            return {}
        with torch.inference_mode():
            self.processor.add_inputs_to_inference_session(
                self.session,frame_idx=self.index-1,obj_ids=list(seeds),
                input_masks=list(seeds.values()))
            output=self.model(inference_session=self.session,frame_idx=self.index-1)
            return self._outputs(output,shape)


def _prefix(series,ident):
    return f"{series}:{int(ident):04d}"


def _predecessor(directory,start,roi,model_id):
    """Only continue an adjacent, unambiguous saved observation."""
    if start<=0:
        return None
    options=[]
    for path in (directory/"visual").glob("*/manifest.json"):
        if not cache._safe_chain(directory,path):
            continue
        try:
            d=vr.load_json(path)
            if (d.get("kind")!="objects" or d.get("object_version")!=VERSION or
                d.get("roi")!=roi or d.get("model_identity")!=model_id or
                abs(float(d["end"])-start)>1e-6 or d["start"]>=d["end"]):
                continue
            tail=path.parent/"object-tail.npz"
            last=d.get("last_frame_time")
            if last is None or not 0<=start-last<=.60:
                continue
            if not cache._safe_chain(directory,tail):
                continue
            options.append((float(d["start"]),str(path),d,tail))
        except (OSError,ValueError,TypeError,KeyError):
            continue
    if not options:
        return None
    options.sort(key=lambda x:(-x[0],x[1]))
    # Independent track series should not silently merge.
    if len({x[2].get("series") for x in options})!=1:
        return None
    _,_,d,tail=options[0]
    try:
        with np.load(tail,allow_pickle=False) as z:
            rgb=z["image"]
            ids=z["ids"]
            masks=z["masks"]
        if (rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or
            len(ids)>MAX_OBJECTS or masks.shape!=(len(ids),*rgb.shape[:2]) or
            len(set(map(int,ids)))!=len(ids)):
            return None
        cache.touch(tail)
        cache.touch(Path(d["manifest"]))
        return d,rgb,{int(i):m.astype(bool) for i,m in zip(ids,masks)}
    except (OSError,ValueError,KeyError):
        return None


def _boundary_cut(old,new,step):
    if old.shape!=new.shape:
        return True
    detect=visual._cut_detector(step)
    if detect is None:
        # If no shot detector is available, do not assert continuity over
        # a large change. This only guards the cached page boundary.
        return float(np.abs(old.astype(np.float32)-new).mean())>42
    detect(0,np.ascontiguousarray(old[:,:,::-1]))
    return detect(1,np.ascontiguousarray(new[:,:,::-1]))


def _compact(d):
    result=dict(d)
    result.pop("trajectory",None)
    result.pop("discoveries",None)
    result["trajectory_rows"]=len(d.get("trajectory",[]))
    result["discovery_passes"]=len(d.get("discoveries",[]))
    return result


def observe_objects(source,start,end,roi,cache_dir=None,cookiefile=None,device="auto"):
    import torch
    from model_runtime import POOL
    selected,_=sam.runtime(device)
    limit,budget=_capacity(selected,end-start)
    attempts=[]
    for target in ([selected,"cpu"] if device=="auto" and selected=="cuda" else [selected]):
        if target!=selected:
            limit,budget=_capacity(target,end-start)
        while True:
            try:
                result=_observe_objects(source,start,end,roi,cache_dir,cookiefile,target,limit,budget)
                if attempts:
                    result={**result,"resource_retries":attempts}
                return result
            except Exception as exc:
                if not (isinstance(exc,(MemoryError,torch.cuda.OutOfMemoryError)) or
                        "out of memory" in str(exc).lower()):
                    raise
                attempts.append({"device":target,"capacity":limit,"reason":str(exc)[:300]})
                # No model or session references from the failed call are
                # retained here. Retry with fewer tracks before changing device.
                if limit<=1 and (target=="cpu" or device!="auto"):
                    raise
            POOL.discard("sam2-auto-mask",target)
            POOL.discard("sam2",target)
            if limit<=1:
                break
            limit=max(1,limit//2)
    raise vr.VideoError("Insufficient resources for object observation.")


def _observe_objects(source,start,end,roi,cache_dir=None,cookiefile=None,device="auto",limit=None,budget=None):
    """Discover new regions and propagate multiple object masks in a bounded page."""
    from PIL import Image,ImageDraw
    from sensory_window import contact_sheet
    from temporal_evidence import _pixel_image
    from object_continuity import save_reference,prior_objects,link
    path=sam.model_path()
    if path is None:
        raise vr.VideoError("Automatic objects require the existing local SAM2 model; see README.")
    if not 0<=start<=end or end-start>12.000001:
        raise vr.VideoError("Object observation requires a range of at most 12 seconds, or a visual instant.")
    root=vr.cache_root(cache_dir)
    src,local,directory=vr.source_cache(source,root)
    model_id=[str(path),[list(x) for x in sam.identity(path)]]
    prev=_predecessor(directory,start,roi,model_id) if end>start else None
    prior=prev[0] if prev else None
    series=prior["series"] if prior else __import__("hashlib").sha256(
        vr.json.dumps([VERSION,src,start,roi,model_id],sort_keys=True).encode()).hexdigest()[:12]
    selected_device,_=sam.runtime(device)
    if limit is None:
        limit,budget=_capacity(selected_device,end-start)
    src,local,directory,folder=visual._entry(src,root,cookiefile,
                 [VERSION,start,end,roi,model_id,selected_device,limit,prior["manifest"] if prior else None])
    hit=visual._cached(folder)
    if hit and not hit.get("warnings") and cache._safe_chain(directory,folder/"object-tail.npz") and all(
          cache._safe_chain(directory,Path(x["asset"])) and
          cache._safe_chain(directory,Path(x["reference"])) for x in hit.get("objects",[])):
        return _compact(hit)
    media=visual._media(src,local,directory,cookiefile)
    point=start==end
    requested_end=end
    plan,next_start,sampling=_tracking_plan(media,start,end,roi)
    if next_start is not None:
        end=next_start
    cuts=visual._shot_scan(media,start,end) if not point else {"boundaries":[],"status":"point"}
    targets=[r["presentation_time"] for r in plan]
    generator=_generator(path,selected_device)
    history=prior_objects(directory,start)
    tracker=None
    next_id=int(prior["next_id"]) if prior else 1
    summaries={}
    trajectory=[]
    discoveries=[]
    frames=[]
    warnings=[]
    last_image=last_time=first_time=None
    last_masks={}
    last_discovery=-math.inf
    previous_seen=set()
    carried=set()
    deferred_carried=[]
    continuation="not_requested" if not prior else "pending"
    seen_pts=set()
    preview_times=[]
    previous_rgb=None

    def track_engine():
        nonlocal tracker
        if tracker is None:
            tracker=MultiTracker(path,selected_device)
        return tracker

    def register(ident,mask,score,t,image,basis):
        detail=sam.mask_details(mask)
        if detail is None:
            return
        x,y,w,h=detail["roi"]
        box=(max(0,math.floor(x*image.width)),max(0,math.floor(y*image.height)),
             min(image.width,max(1,math.ceil((x+w)*image.width))),
             min(image.height,max(1,math.ceil((y+h)*image.height))))
        asset=folder/f"object-{ident:06d}.jpg"
        visual._save(image.crop(box),asset)
        reference=folder/f"object-ref-{ident:06d}.png"
        save_reference(image,mask,reference)
        summaries[ident]={"object_id":_prefix(series,ident),"number":ident,
                "first_seen":t,"last_seen":t,"observed_samples":0,
                "first_roi":detail["roi"],"last_roi":detail["roi"],
                "asset":str(asset),"reference":str(reference),"proposal_score":score,"identity_basis":basis,
                "reappearance_count":0}

    with closing(decoder.iter_exact(media,targets)) as seq:
        for frame,info in seq:
            t=info["actual_time"]
            if not point and not start<=t<end:
                continue
            pts=(info["stream_index"],info["pts"],info["time_base"])
            if pts in seen_pts:
                continue
            seen_pts.add(pts)
            if first_time is None:
                first_time=t
            image=_pixel_image(frame,roi,640)
            rgb=np.asarray(image.convert("RGB"))
            shape=rgb.shape[:2]
            cut=(last_time is not None and (visual._crossed_boundary(cuts,last_time,t) or
                   previous_rgb.shape!=rgb.shape or t-last_time>max(.75,STEP*3)))
            visible={}
            if last_time is None and prev:
                old,seeds=prev[1],prev[2]
                if seeds and not _boundary_cut(old,rgb,STEP):
                    # Resource pressure can reduce the next page's ceiling.
                    # Keep the longest-observed tracks first and report omissions.
                    if len(seeds)>limit:
                        counts={s["number"]:s.get("observed_samples",0) for s in prior.get("objects",[])}
                        ordered=sorted(seeds,key=lambda i:(-counts.get(i,0),i))
                        deferred_carried=[_prefix(series,i) for i in ordered[limit:]]
                        seeds={i:seeds[i] for i in ordered[:limit]}
                    engine=track_engine()
                    engine.step(Image.fromarray(old),seeds)
                    visible=engine.step(image)
                    carried=set(visible)
                    continuation="reseeded_from_adjacent_masks"
                    for ident,(mask,score) in visible.items():
                        register(ident,mask,None,t,image,"adjacent_page_mask_prompt")
                else:
                    continuation="boundary_cut_or_no_visible_reference"
            elif cut and tracker is not None:
                tracker.reset()
            elif tracker is not None and tracker.session.get_obj_num():
                visible=tracker.step(image)
            # Discover newcomers periodically and whenever no object remains.
            # Faster rediscovery after a loss; don't rerun the mask generator
            # on every native frame merely because video memory is dense.
            do_discover=(last_time is None or cut or t-last_discovery>=1.0-1e-6 or
                         bool(previous_seen-set(visible)) and t-last_discovery>=.20 or
                         not visible and t-last_discovery>=.4)
            if do_discover:
                candidates=discover(image,generator)
                new_candidates=_new_candidates(candidates,visible)
                seeds={}
                known=tracker.session.get_obj_num() if tracker else 0
                # Retain SAM2's lost-object memory until the bounded capacity
                # is needed for new proposals. Reset only with visible masks.
                capacity=max(0,limit-known)
                reset_for_capacity=False
                if len(new_candidates)>capacity and known>len(visible) and len(visible)<limit:
                    track_engine().reset()
                    reset_for_capacity=True
                    seeds={ident:mask for ident,(mask,_) in visible.items()}
                    capacity=limit-len(seeds)
                added=[]
                omitted=max(0,len(new_candidates)-capacity)
                for mask,score in new_candidates[:capacity]:
                    ident=next_id
                    next_id+=1
                    seeds[ident]=mask
                    register(ident,mask,score,t,image,"automatic_mask_proposal")
                    added.append(ident)
                if seeds:
                    engine=track_engine()
                    if engine.session.get_obj_num():
                        visible=engine.add_current(seeds,shape)
                    else:
                        visible=engine.step(image,seeds)
                discoveries.append({"time":t,"candidate_count":len(candidates),
                                    "new_objects":[_prefix(series,i) for i in added],
                                    "capacity":limit,"untracked_candidates":omitted,
                                    "active_tracks":engine.session.get_obj_num() if seeds else known,
                                    "reset_lost_memory_for_capacity":reset_for_capacity})
                last_discovery=t
            observed=[]
            new_ids=set()
            for ident,(mask,score) in visible.items():
                detail=sam.mask_details(mask)
                if detail is None:
                    continue
                if ident not in summaries:
                    register(ident,mask,None,t,image,"native_sam2_memory")
                s=summaries[ident]
                if not s["observed_samples"] and s["identity_basis"]!="adjacent_page_mask_prompt":
                    new_ids.add(ident)
                reappeared=s["observed_samples"]>0 and ident not in previous_seen
                if reappeared:
                    s["reappearance_count"]+=1
                s.update(last_seen=t,last_roi=detail["roi"],observed_samples=s["observed_samples"]+1)
                observed.append({"object_id":s["object_id"],"time":t,
                    "status":"reappeared_candidate" if reappeared else "visible",
                    "object_score_logit":round(score,5),**detail})
            if new_ids:
                # The native tracker keeps its own identities within a shot.
                # Across cuts or independent pages, add only reference links.
                candidates=[summaries[i] for i in new_ids]
                old=[s for i,s in summaries.items() if i not in visible and s["observed_samples"]]
                try:
                    matches=link(directory,candidates,old+history,
                                 {_prefix(series,i) for i in visible})
                    for s in candidates:
                        match=matches.get(s["object_id"])
                        if match:
                            s["appearance_link"]=match
                except Exception as exc:
                    message="Object reference association unavailable: "+str(exc)
                    if message not in warnings:
                        warnings.append(message)
            for row in observed:
                s=summaries[int(row["object_id"].split(":")[-1])]
                if s.get("appearance_link"):
                    row["appearance_link"]=s["appearance_link"]
            _contact_candidates(observed)
            trajectory.extend(observed)
            # An unreturned mask is not proof of absence; retain the exact
            # observation where the tracker lost its earlier hypothesis.
            for ident in sorted(previous_seen-set(visible)):
                if ident in summaries:
                    trajectory.append({"object_id":_prefix(series,ident),"time":t,
                                       "status":"shot_boundary" if cut else "not_observed",
                                       "roi":None,"needs_reconfirmation":True})
            previous_seen=set(visible)
            # Save a few labelled frames as navigation evidence, not raw masks.
            if not frames or len(frames)<6 and (cut or t-preview_times[-1]>=max(.4,(end-start)/5)):
                panel=image.copy()
                draw=ImageDraw.Draw(panel)
                palette=("#60d6e5","#f2c35d","#8bd28c","#f58ca2","#c0a4ff","#f6a16e")
                for row in observed:
                    ident=int(row["object_id"].split(":")[-1])
                    x,y,w,h=row["roi"]
                    xy=(round(x*panel.width),round(y*panel.height),
                        round((x+w)*panel.width),round((y+h)*panel.height))
                    color=palette[(ident-1)%len(palette)]
                    draw.rectangle(xy,outline=color,width=2)
                    draw.text((xy[0]+2,max(0,xy[1]-12)),str(ident),fill=color,
                              stroke_width=1,stroke_fill="black")
                file=folder/f"sample-{len(frames):04d}.jpg"
                visual._save(panel,file)
                frames.append({**info,"time":t,"path":str(file),"width":panel.width,
                               "height":panel.height,"annotated":True})
                preview_times.append(t)
            last_image,last_time=rgb.copy(),t
            previous_rgb=rgb
            last_masks={i:mask.copy() for i,(mask,_) in visible.items()}
    if last_image is None:
        raise vr.VideoError("No decoded video frame in the object observation scope.")
    # A portable numeric boundary record, never a serialized torch session.
    # The following adjacent page re-prompts the native video model.
    tail=folder/"object-tail.npz"
    tmp=folder/"object-tail.tmp.npz"
    ids=np.asarray(list(last_masks),dtype=np.int64)
    masks=np.asarray(list(last_masks.values()),dtype=np.uint8).reshape(len(ids),*last_image.shape[:2])
    np.savez_compressed(tmp,image=last_image,ids=ids,masks=masks)
    tmp.replace(tail)
    objects=[s for _,s in sorted(summaries.items()) if s["observed_samples"]]
    if not objects:
        warnings.append("No stable mask proposals were tracked in this scope.")
    result={"source":src,"kind":"objects","object_version":VERSION,"model_identity":model_id,
            "start":start,"end":end,"requested_end":requested_end,
            "roi":roi,"coordinate_space":"selected_region" if roi else "display_frame",
            "method":"Transformers SAM2 automatic masks + native multi-object video memory",
            "series":series,"next_id":next_id,"continuation":continuation,
            "previous_manifest":prior["manifest"] if prior else None,
            "carried_objects":[_prefix(series,i) for i in sorted(carried)],
            "deferred_carried_objects":deferred_carried,
            "first_frame_time":first_time,"last_frame_time":last_time,"tail":str(tail),
            "sampling":sampling,
            "object_capacity":{**(budget or {}),"effective_limit":limit,
                               "peak_active_tracks":max((d["active_tracks"] for d in discoveries),default=0)},
            "untracked_proposals":sum(d["untracked_candidates"] for d in discoveries),
            "contact_candidate_rows":sum(bool(r.get("contact_candidates")) for r in trajectory),
            "observed_frame_count":len(seen_pts),"shot_scan":cuts,
            "objects":objects,"trajectory":trajectory,"discoveries":discoveries,"frames":frames,
            "preview":contact_sheet(frames,folder/"preview.jpg"),"warnings":warnings,
            "note":"Class-agnostic mask proposals may describe parts or surfaces. IDs are native track hypotheses. Contact candidates are overlapping boxes, not a confirmed occlusion or identity swap. Not observed means the previous mask was not returned, not absence. Adjacent pages are re-prompted from visible masks, not full model state. Cuts create new IDs with optional masked appearance or geometric reference links; links do not establish identity. Resource ceilings are estimates; untracked proposals and deferred carried objects report capacity-related omissions."}
    if next_start is not None:
        result["next_start"]=next_start
    return _compact(visual._finish(folder,result))
