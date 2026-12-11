"""Motion-defined boundaries and local temporal spectra from decoded frames."""
from __future__ import annotations

import math


class Structure:
    def __init__(self,h,w):
        import numpy as np
        self.h,self.w=h,w
        self.span=max(1,round(max(h,w)/80))
        self.contrast=np.zeros((h,w),np.float32)
        self.support=np.zeros((h,w),np.float32)
        scale=min(1.,64/max(h,w))
        self.sw,self.sh=max(1,round(w*scale)),max(1,round(h*scale))
        self.samples=[]
        self.times=[]

    def add_frame(self,rgb,t):
        import cv2
        # Keep all native timestamps, with a bounded spatial grid. Include
        # chromatic changes which an ordinary grayscale scan can miss.
        self.samples.append(cv2.resize(rgb,(self.sw,self.sh),interpolation=cv2.INTER_AREA))
        self.times.append(t)

    def add_flow(self,flow,valid,dt):
        import numpy as np
        # Spatial derivatives of a supported correspondence reveal motion
        # boundaries even where no persistent appearance edge exists.
        for axis,length in ((1,self.w),(0,self.h)):
            d=min(self.span,length-1)
            if d<=0:
                continue
            lo=[slice(None)]*2
            hi=lo.copy()
            mid=lo.copy()
            lo[axis]=slice(0,length-d)
            hi[axis]=slice(d,length)
            mid[axis]=slice(d//2,d//2+length-d)
            lo,hi,mid=tuple(lo),tuple(hi),tuple(mid)
            ok=valid[lo]&valid[hi]
            delta=np.linalg.norm(flow[hi]-flow[lo],axis=2)
            self.contrast[mid]+=np.where(ok,delta,0)
            self.support[mid]+=ok*dt

    def _spectrum(self,stable_shape):
        import numpy as np
        from scipy.fft import rfft,rfftfreq
        from scipy.signal import detrend
        times=np.asarray(self.times,dtype=np.float64)
        meta={"status":"unavailable","grid_size":[self.sw,self.sh],
              "signals":["luma","red_minus_green_half","blue_minus_green_half"],
              "min_cycles":3,"min_amplitude":.02,"min_concentration":.60}
        if len(times)<12 or not stable_shape:
            meta["reason"]="Too few frames or changing source geometry."
            return {},meta
        gaps=np.diff(times)
        if np.any(gaps<=0) or gaps.max()>3*np.median(gaps):
            meta["reason"]="Duplicate timestamps or a large temporal gap; no spectrum inferred across it."
            return {},meta
        span=times[-1]-times[0]
        step=span/(len(times)-1)
        freqs=rfftfreq(len(times),step)
        lo,hi=3/span,min(.4/gaps.max(),.4/step)
        bins=np.flatnonzero((freqs>=lo)&(freqs<=hi))
        if not len(bins):
            meta["reason"]="Insufficient duration or cadence for three supported cycles."
            return {},meta
        # Resample only inside observed coverage. The conservative upper
        # frequency bound uses the largest actual gap, not nominal FPS.
        grid=np.linspace(times[0],times[-1],len(times))
        indices=np.searchsorted(times,grid,side="right").clip(1,len(times)-1)
        weight=((grid-times[indices-1])/gaps[indices-1]).astype(np.float32)[:,None,None,None]
        rgb=np.asarray(self.samples,dtype=np.float32)/255.
        rgb=rgb[indices-1]*(1-weight)+rgb[indices]*weight
        red,green,blue=np.moveaxis(rgb,-1,0)
        signal=np.stack((.299*red+.587*green+.114*blue,
                         .5*(red-green),.5*(blue-green)),axis=-1)
        signal=detrend(signal,axis=0,type="linear")
        window=np.hanning(len(times)).astype(np.float32)
        z=rfft(signal*window[:,None,None,None],axis=0)
        power=np.abs(z)**2
        peaks=bins[np.argmax(power[bins],axis=0)]
        def at(values,index):
            return np.take_along_axis(values,index[None,...],axis=0)[0]
        peak=at(z,peaks)
        # A Hann-window sinusoid spreads into nearby bins. Retain the
        # concentration of that band relative to all non-DC power.
        band=at(power,peaks-1)+at(power,peaks)+at(power,peaks+1)
        total=power[1:].sum(axis=0)
        concentration=np.divide(band,total,out=np.zeros_like(total),where=total>1e-12).clip(0,1)
        amplitude=2*np.abs(peak)/window.sum()
        supported=(amplitude>=meta["min_amplitude"])&(concentration>=meta["min_concentration"])
        fields={"structure_frame_times":times,
                "spectrum_frequency_hz":freqs[peaks].astype(np.float32),
                "spectrum_amplitude":amplitude.astype(np.float32),
                "spectrum_concentration":concentration.astype(np.float32),
                "spectrum_phase_rad":np.angle(peak).astype(np.float32),
                "spectrum_supported":supported}
        meta.update(status="measured",first_time=float(times[0]),last_time=float(times[-1]),
                    max_gap_seconds=float(gaps.max()),frequency_range_hz=[float(freqs[bins[0]]),float(freqs[bins[-1]])],
                    bin_spacing_hz=float(freqs[1]),supported_cells=int(supported.any(axis=2).sum()),
                    resampled_uniformly=True)
        return fields,meta

    def finish(self,folder,paired_seconds,stable_shape):
        import cv2
        import numpy as np
        from PIL import Image,ImageDraw,ImageOps
        from motion_evidence import _save
        contrast=np.divide(self.contrast,self.support,out=np.zeros_like(self.contrast),where=self.support>0)
        fields={"motion_contrast_px_per_second":contrast,
                "motion_contrast_support_seconds":self.support}
        spectral,meta=self._spectrum(stable_shape)
        fields.update(spectral)
        panels=[]
        valid=self.support>0
        scale=max(1.,float(np.percentile(contrast[valid],99))) if valid.any() else 1.
        if valid.any():
            image=Image.fromarray((np.clip(contrast/scale,0,1)*255).astype(np.uint8)).convert("RGB")
            panels.append((f"Motion contrast / white={scale:.1f} px/s",image))
            support=(self.support/max(2*paired_seconds,1e-9)).clip(0,1)
            panels.append(("Motion contrast / valid support",Image.fromarray((support*255).astype(np.uint8)).convert("RGB")))
        if meta["status"]=="measured":
            good=spectral["spectrum_supported"]
            amp=spectral["spectrum_amplitude"]
            channel=np.argmax(np.where(good,amp,-1),axis=2)
            mask=good.any(axis=2)
            def chosen(key):
                return np.take_along_axis(spectral[key],channel[:,:,None],axis=2)[:,:,0]
            def hue_image(hue,value):
                hsv=np.stack((hue,np.full_like(hue,255),np.where(mask,value,0)),axis=-1).astype(np.uint8)
                return Image.fromarray(cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB))
            a,b=meta["frequency_range_hz"]
            # Red through green to blue, black for unsupported cells.
            hue=120*np.clip((chosen("spectrum_frequency_hz")-a)/max(b-a,1e-9),0,1)
            strength=chosen("spectrum_concentration")*255
            panels.append((f"Frequency: red {a:.2f} / blue {b:.2f} Hz",hue_image(hue,strength)))
            phase=np.mod(chosen("spectrum_phase_rad"),2*np.pi)*90/np.pi
            panels.append(("Phase: red 0 / cyan pi (same frequency/signal)",hue_image(phase,strength)))
            panels.append(("Signal: gray Y / red R-G / blue B-G",
                           Image.fromarray(np.where(mask[:,:,None],np.array([[200,200,200],[255,75,75],[80,130,255]],np.uint8)[channel],0).astype(np.uint8))))
            panels.append(("Periodic band concentration (white=1)",
                           Image.fromarray(np.where(mask,strength,0).astype(np.uint8)).convert("RGB")))
        preview=None
        if panels:
            cw,ch=384,290
            canvas=Image.new("RGB",(cw*2,ch*math.ceil(len(panels)/2)),"#171717")
            draw=ImageDraw.Draw(canvas)
            for i,(label,image) in enumerate(panels):
                x,y=(i%2)*cw,(i//2)*ch
                draw.text((x+8,y+7),label,fill="white")
                image=ImageOps.contain(image,(cw-12,ch-28),method=Image.Resampling.NEAREST)
                canvas.paste(image,(x+(cw-image.width)//2,y+23+(ch-28-image.height)//2))
            preview=folder/"temporal-structure.jpg"
            _save(canvas,preview)
        return fields,{"preview":str(preview) if preview else None,
                       "motion_neighbor_distance_px":self.span,"motion_contrast_scale_px_per_second":scale,
                       "spectrum":meta,
                       "note":"Motion contrast measures local flow differences, not object boundaries guaranteed by segmentation. "
                              "Support sums valid horizontal/vertical neighbor durations. Spectral estimates describe local display-coordinate color signals; "
                              "phase is relative to the first resampled time, comparable only for the same signal and frequency. "
                              "A spectral peak may arise from camera motion, moving textures, cuts or flicker, not necessarily an object's repetition."}
