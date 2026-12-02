"""ArUco video restoration without camera or robot poses.

Use scan, audit, view, or group. Read VIDEO_WORKFLOW.md for scene configuration.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import av
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
DICTIONARY = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
cv.setNumThreads(2)


def make_detector():
    p = cv.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMax = 73
    p.adaptiveThreshWinSizeStep = 12
    p.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    p.minDistanceToBorder = 1
    p.errorCorrectionRate = .56
    return cv.aruco.ArucoDetector(DICTIONARY, p)


def project(matrix, points):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def decode(path, gray=False):
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 3
        for frame in source.decode(stream):
            yield frame, frame.to_ndarray(format='gray' if gray else 'bgr24')


def image_at(path, seconds):
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        pts = round(seconds / stream.time_base) + (stream.start_time or 0)
        source.seek(max(0, pts), stream=stream, backward=True)
        for frame in source.decode(stream):
            if frame.pts is not None and frame.pts >= pts:
                return frame.to_ndarray(format='bgr24')
    raise ValueError(f'{path}: no frame at {seconds} seconds')


def render(source, target, process, replacement_intervals=(), prior=None):
    """Encode with source PTS and duration rather than resampling the input."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    working = target.with_name(target.stem + '.partial.mp4')
    count = 0
    timing = {}
    if bool(replacement_intervals) != bool(prior):
        raise ValueError('A prior video and replacement intervals must be supplied together')
    prior_frames = iter(decode(prior)) if prior is not None else None
    with av.open(str(source)) as src, av.open(str(working), 'w', options={'movflags': '+faststart'}) as dst:
        ins = src.streams.video[0]
        ins.codec_context.thread_count = 3
        out = dst.add_stream('libx264', rate=ins.base_rate or Fraction(30))
        out.width, out.height = ins.width, ins.height
        out.pix_fmt = 'yuv420p'
        out.time_base = ins.time_base
        out.codec_context.time_base = ins.time_base
        out.codec_context.thread_count = 3
        out.options = {'crf': '16', 'preset': 'veryfast', 'bf': '0'}
        for name in ('color_range','color_primaries','color_trc','colorspace'):
            setattr(out.codec_context,name,getattr(ins.codec_context,name))
        for index, frame in enumerate(src.decode(ins)):
            if frame.pts is None:
                raise ValueError(f'{source}: frame {index} has no PTS')
            if prior_frames is not None:
                other, last=next(prior_frames)
                if other.pts*other.time_base != frame.pts*frame.time_base:
                    raise ValueError('The prior video timestamps do not match')
            if replacement_intervals and not any(a<=frame.time<=b for a,b in replacement_intervals):
                result=last
            else:
                result=process(index, frame.time, frame.to_ndarray(format='bgr24'))
            replacement = av.VideoFrame.from_ndarray(result, format='bgr24')
            replacement.pts = frame.pts
            replacement.time_base = frame.time_base
            timing[replacement.pts] = frame.duration
            for packet in out.encode(replacement):
                packet.duration = timing.pop(packet.pts, packet.duration)
                dst.mux(packet)
            if (index+1) % 1000 == 0:
                print(f'{target.name}: {index+1} frames', flush=True)
            count += 1
        for packet in out.encode():
            packet.duration = timing.pop(packet.pts, packet.duration)
            dst.mux(packet)
    if not count:
        raise ValueError(f'{source}: no video frames')
    working.replace(target)
    print(f'{target.name}: {count} frames written', flush=True)
    return count


def find_tags(gray, finder, ids=None, variants=True):
    images=[(gray,1.)]
    if variants:
        images.extend([
            (cv.resize(gray,None,fx=.66,fy=.66,interpolation=cv.INTER_AREA),.66),
            (cv.createCLAHE(3.,(6,6)).apply(gray),1.),
        ])
    found=[]
    for image, scale in images:
        corners, labels, _ = finder.detectMarkers(image)
        if labels is None:
            continue
        for label, q in zip(labels.flat,corners):
            q=q.reshape(4,2)/scale
            if ids is not None and label not in ids:
                continue
            if abs(cv.contourArea(q)) < 48:
                continue
            dist = min((np.linalg.norm(quad.mean(0)-q.mean(0)) for _,quad in found),default=np.inf)
            if dist < max(5, .12*np.sqrt(abs(cv.contourArea(q)))):
                continue
            found.append((int(label),q))
    return found


def scan(source, output, step, allowed):
    finder=make_detector()
    found={}
    counts=Counter()
    for index,(frame,gray) in enumerate(decode(source, gray=True)):
        if index % step:
            continue
        tags=find_tags(gray,finder,allowed)
        found[index]=[[label,quad.tolist()] for label,quad in tags]
        counts.update(label for label,_ in tags)
        if index%1000==0:
            print(f'{Path(source).name}: scan {index}',flush=True)
    save_json(output,found)
    print(f'{Path(source).name}: {dict(counts)}',flush=True)


def draft_references(source, output, preview, allowed, stride_seconds):
    """Propose reviewable marker anchors for a new view, including repeated IDs."""
    detector=make_detector()
    with av.open(str(source)) as video:
        stream=video.streams.video[0]
        duration=(stream.duration or 0)*stream.time_base
    if not duration:
        raise ValueError(f'{source}: duration required for draft generation')
    references=[]
    images=[]
    last_features=None
    for seconds in np.arange(0,float(duration),stride_seconds):
        frame=image_at(source,float(seconds))
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        key=cv.resize(gray,(106,60),interpolation=cv.INTER_AREA)
        if last_features is not None and np.mean(cv.absdiff(key,last_features))<5:
            continue
        detections=find_tags(gray,detector,allowed)
        if not detections:
            continue
        last_features=key
        panel=frame.copy()
        for marker,corners in detections:
            if abs(cv.contourArea(corners))<95:
                continue
            center=corners.mean(0).round(1)
            poly=marker_polygon(corners,.15)
            local=marker_polygon(corners,.40)
            label=f'f{len(references)+1:03d}-id{marker}'
            material=classify_surface(frame,poly)
            references.append({
                'name':label,'time':float(seconds),
                'range':[max(0,float(seconds-stride_seconds)),min(float(duration),float(seconds+stride_seconds))],
                'material':material,'polygons':[poly.round(1).tolist()],
                'support':local.round(1).tolist(),'anchor_id':marker,
                'anchor_center':center.tolist(),'protect':True,
            })
            cv.polylines(panel,[np.rint(poly).astype(np.int32)],True,(85,230,135),2,cv.LINE_AA)
            cv.putText(panel,label,tuple(np.rint(center).astype(int)),0,.46,(20,240,255),2,cv.LINE_AA)
        panel=cv.resize(panel,(340,192),interpolation=cv.INTER_AREA)
        cv.putText(panel,f'{seconds:.1f} sec',(8,181),0,.56,(20,250,255),2,cv.LINE_AA)
        images.append(panel)
    save_json(output,{'kind':'wrist','references':references})
    if preview and images:
        while len(images)%4:
            images.append(np.zeros_like(images[0]))
        for first in range(0,len(images),32):
            page=images[first:first+32]
            sheet=np.vstack([np.hstack(page[i:i+4]) for i in range(0,len(page),4)])
            name=preview.with_name(f'{preview.stem}_{first//32+1:02d}{preview.suffix}')
            name.parent.mkdir(parents=True,exist_ok=True)
            if not cv.imwrite(str(name),sheet):
                raise OSError(f'Could not write {name}')
    print(f'{Path(source).name}: {len(references)} draft reference surfaces',flush=True)


def save_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1)+'\n')


def outline(shape, polygons):
    ans=np.zeros(shape,np.uint8)
    cv.fillPoly(ans,[np.rint(p).astype(np.int32) for p in polygons],255)
    return ans


def stable_shift(reference, current, bounds, reject=4.5):
    measurements=[]
    for x1,y1,x2,y2 in bounds:
        a=reference[y1:y2,x1:x2]
        b=current[y1:y2,x1:x2]
        window=cv.createHanningWindow(a.shape[::-1],cv.CV_32F)
        (dx,dy), score=cv.phaseCorrelate(a.astype(np.float32),b.astype(np.float32),window)
        if score > .31 and np.isfinite(dx+dy) and max(abs(dx),abs(dy))<reject:
            measurements.append([dx,dy])
    return np.median(measurements,axis=0) if measurements else np.zeros(2)


class StaticSurface:
    def __init__(self, reference, clean, mask, label, movers=()):
        x,y,w,h=cv.boundingRect(mask)
        height,width=mask.shape
        self.bounds = (max(0,x-24), max(0,y-24), min(width,x+w+24),min(height,y+h+24))
        l,t,r,b=self.bounds
        self.reference=reference[t:b,l:r].astype(np.float32)
        self.clean=clean[t:b,l:r].astype(np.float32)
        self.mask=mask[t:b,l:r]
        self.label=label
        self.markers=[]
        self.movers=movers
        self.pose=np.float64([[1,0,0],[0,1,0]])
        self.last_pose=None

    def add_marker(self, polygon, corners=None, marker_id=None):
        l,t,_,_=self.bounds
        shifted=None if corners is None else corners-[l,t]
        self.markers.append((outline(self.mask.shape,[polygon-[l,t]]),shifted,marker_id))

    def paint(self, frame, shift, time, find):
        l,t,r,b=self.bounds
        # Extract the current image in the same coordinate system as the atlas.
        x,y=np.rint(shift).astype(int)
        frac=shift-(x,y)
        dst=frame[t+y:b+y,l+x:r+x]
        if dst.shape[:2] != self.mask.shape:
            return
        pose=np.float64([[1,0,frac[0]],[0,1,frac[1]]])
        use_local=any(a<=time<=b for a,b in self.movers)
        if use_local:
            current_gray=cv.cvtColor(dst,cv.COLOR_BGR2GRAY)
            markers=find_tags(current_gray,find,variants=True)
            pairs=[]
            for _,corners,mid in self.markers:
                if corners is None:
                    continue
                valid=[q for code,q in markers if code==mid and np.linalg.norm(q.mean(0)-corners.mean(0))<22]
                if len(valid)==1:
                    pairs.append((corners,valid[0]))
            if pairs:
                a,b=(np.vstack(parts).astype(np.float32) for parts in zip(*pairs))
                estimated,inliers=cv.estimateAffinePartial2D(a,b,method=cv.RANSAC,ransacReprojThreshold=2.4)
                if estimated is not None and inliers.sum()>=4:
                    scale=np.linalg.norm(estimated[:,0])
                    if .83<scale<1.18 and abs(estimated[0,1])<.21:
                        center=np.float32([[dst.shape[1]/2,dst.shape[0]/2]])
                        shift_center=np.linalg.norm(cv.transform(center[None],estimated)[0]-center)
                        if shift_center<24:
                            pose=estimated if self.last_pose is None or time-self.last_pose>.20 else .79*estimated+.21*self.pose
                            self.pose=pose
                            self.last_pose=time
            if self.last_pose is not None and time-self.last_pose<.17:
                pose=self.pose
        layers=self.mask.shape[::-1]
        ref=cv.warpAffine(self.reference,pose,layers,borderMode=cv.BORDER_REPLICATE)
        clean=cv.warpAffine(self.clean,pose,layers,borderMode=cv.BORDER_REPLICATE)
        mask=cv.warpAffine(self.mask,pose,layers,flags=cv.INTER_NEAREST)>0
        live=dst.astype(np.float32)
        diff=live-ref
        mono=diff.mean(2)
        # A shadow changes brightness over broad areas. Gloss, moving tools
        # and cables cause a contiguous color or structural mismatch.
        trusted=(np.abs(mono)<27)&(np.max(np.abs(diff-mono[...,None]),axis=2)<16)
        bias=np.divide(cv.GaussianBlur(mono*trusted,(0,0),7),
                       np.maximum(cv.GaussianBlur(trusted.astype(np.float32),(0,0),7),.2))
        bias=np.clip(bias,-24,22)
        soft=cv.GaussianBlur(np.abs(diff-bias[...,None]).mean(2),(3,3),.7)
        blue,green,red=np.moveaxis(live,2,0)
        ob,og,orr=np.moveaxis(ref,2,0)
        cable=(red-green>34)&(red-blue>65)&(red>115)
        cable &= ~((orr-og>27)&(orr-ob>52))
        mismatch=(soft>40)&(~trusted)
        # A registration error is usually a thin edge entirely inside the
        # printed pattern. Require support from outside the repair mask.
        strong=cv.morphologyEx(mismatch.astype(np.uint8),cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        strong=cv.morphologyEx(strong,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
        # Only dilate components touching the sticker boundary, while keeping
        # a small complete occluder inside the mask if its color is unusual.
        n,idx,stats,_=cv.connectedComponentsWithStats(strong)
        collar=cv.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8))>0
        contacts=np.unique(idx[(~mask)&collar])
        significant=[i for i in contacts if i and stats[i,cv.CC_STAT_AREA]>=32]
        protect=np.isin(idx,significant)
        # Foreground can have locally similar gray pixels inside a sticker.
        # Grow the foreground connection before protecting those pixels.
        outside=(soft>25)&(~mask)
        foreground=cv.morphologyEx(outside.astype(np.uint8),cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        for marker,_,_ in self.markers:
            tile=cv.warpAffine(marker,pose,layers,flags=cv.INTER_NEAREST)>0
            if not tile.any():
                continue
            fringe=(cv.dilate(tile.astype(np.uint8),np.ones((17,17),np.uint8))>0)&~tile
            observed=soft[tile]
            boundary=foreground[fringe].mean()
            center=(observed>35).mean()
            if (boundary>.22 and center>.48) or (boundary>.10 and center>.82):
                wrong=(soft>27)&tile
                wrong=cv.morphologyEx(wrong.astype(np.uint8),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
                dense=(cv.GaussianBlur((soft>33).astype(np.float32),(0,0),3.8)>.52)&tile
                protect |= wrong.astype(bool)|dense
        if (mask&(~trusted)).sum() > .83*mask.sum():
            protect |= mask & (soft>47)
        protect |= cable
        protect=cv.dilate(protect.astype(np.uint8),np.ones((3,3),np.uint8))
        protect=cv.GaussianBlur(protect.astype(np.float32),(3,3),.62)
        # Compare the printed structure as well as color. Large, smooth
        # gripper surfaces can share the color of the black or white cells.
        reference_luma=cv.cvtColor(ref,cv.COLOR_BGR2GRAY)
        live_luma=cv.cvtColor(live,cv.COLOR_BGR2GRAY)
        u=reference_luma-cv.GaussianBlur(reference_luma,(0,0),2.0)
        v=live_luma-cv.GaussianBlur(live_luma,(0,0),2.0)
        visibility=np.zeros(mask.shape,np.float32)
        local_luma=np.clip(live_luma,0,255).astype(np.uint8)
        for marker,corners,marker_id in self.markers:
            tile=cv.warpAffine(marker,pose,layers,flags=cv.INTER_NEAREST)>0
            if not tile.any():
                continue
            if corners is not None:
                mapped=cv.transform(np.float32(corners)[None],pose)[0]
                agree,n_cells=cell_agreement(local_luma,mapped,marker_id)
                if agree and n_cells>=31:
                    # Retain only independently supported foreground in a
                    # fully readable print. A broad shadow is safe to match.
                    protect[tile]=np.maximum(cable[tile],
                        np.where(soft[tile]>63,protect[tile],0))
                    visibility[tile]=1
                    continue
            n=tile.sum()
            scale=max(3,round(np.sqrt(n)*.125))
            w=(2*scale+1,2*scale+1)
            us=cv.boxFilter(u*u,-1,w)
            vs=cv.boxFilter(v*v,-1,w)
            ncc=cv.boxFilter(u*v,-1,w)/np.sqrt(np.maximum(us*vs,6))
            printed=tile&(us>30)
            stable=printed&(ncc>.68)
            fraction=stable.sum()/max(1,printed.sum())
            if fraction>.78:
                visibility[tile]=1
                continue
            if printed.sum()<n*.12:
                # Plain paper has few high-contrast cells. Its white field
                # and border both need to agree with the reference.
                plain=np.abs(diff-bias[...,None]).mean(2)
                visibility[tile]=np.maximum(visibility[tile],
                    np.clip((39-plain[tile])/19,0,1))
                continue
            if fraction<.065:
                continue
            seed=(ncc>.65)&(us>23)&(vs>18)&tile
            coverage=cv.GaussianBlur(seed.astype(np.float32),(0,0),max(2.5,scale*.68))
            inner=np.clip((coverage-.06)/.20,0,1)
            dilated=cv.dilate(inner,np.ones((7,7),np.uint8))
            visibility[tile]=np.maximum(visibility[tile],dilated[tile])
        weights=(1.-protect)*visibility*mask
        inside=weights>0
        dst[inside]=np.clip(np.rint(live[inside]+(clean[inside]+bias[inside,None]-live[inside])
                                              *weights[inside,None]),0,255).astype(np.uint8)


def static_processor(source, config, base):
    raw=image_at(source,float(config['reference_seconds']))
    clean=cv.imread(str(base/config['clean']))
    record=json.loads((base/config['markers']).read_text())['markers']
    if clean is None or clean.shape!=raw.shape:
        raise ValueError('Static repaired reference must have the same size as its video')
    found=find_tags(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),make_detector())
    atlas=raw.copy()
    groups={}
    shifts={}
    for entry in record:
        center=np.float32(entry['center_xy'])
        candidates=[q for m,q in found if m==entry['id'] and np.linalg.norm(q.mean(0)-center)<12]
        if len(candidates)!=1:
            raise ValueError(f"Static clean frame needs an unobstructed {entry['label']}")
        shift=np.median(candidates[0]-np.float32(entry['marker_corners_xy']),axis=0)
        shifts[entry['label']]=shift
        poly=np.float32(entry['repair_polygon_xy'])
        groups.setdefault(entry['label'][0],[]).append((poly,shift,np.float32(entry['marker_corners_xy']),entry['id']))
    for entry in config.get('plain_labels',[]):
        groups.setdefault(entry['group'],[]).append((np.float32(entry['polygon']),shifts[entry['align']],None,None))
    surfaces=[]
    for label, entries in groups.items():
        layer=np.zeros(raw.shape[:2],np.uint8)
        for poly,shift,_,_ in entries:
            mask=outline(raw.shape[:2],[poly+shift])
            x,y,w,h=cv.boundingRect(mask)
            crop=np.s_[y:y+h,x:x+w]
            inv=np.float32([[1,0,x-shift[0]],[0,1,y-shift[1]]])
            pixels=cv.warpAffine(clean,inv,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            valid=mask[crop]>0
            atlas[crop][valid]=pixels[valid]
            layer |= mask
        surface=StaticSurface(raw,atlas,layer,label,config.get('local_motion',{}).get(label,()))
        for poly,shift,corners,marker_id in entries:
            surface.add_marker(poly+shift,None if corners is None else corners+shift,marker_id)
        surfaces.append(surface)
    gray=cv.cvtColor(raw,cv.COLOR_BGR2GRAY)
    roi=config['register']
    if not roi or any(not (0<=x1<x2<=raw.shape[1] and 0<=y1<y2<=raw.shape[0]
                           and min(x2-x1,y2-y1)>4) for x1,y1,x2,y2 in roi):
        raise ValueError('Static registration regions must be valid image rectangles')
    finder=make_detector()
    previous=np.zeros(2)
    def process(_,time,frame):
        nonlocal previous
        shift=stable_shift(gray,cv.cvtColor(frame,cv.COLOR_BGR2GRAY),roi)
        previous=.60*shift+.40*previous
        for surface in surfaces:
            surface.paint(frame,previous,time,finder)
        return frame
    return process


def polygon_bounds(poly, shape, pad=0):
    l,t=np.maximum(np.floor(np.min(poly,axis=0)).astype(int)-pad,0)
    r,b=np.minimum(np.ceil(np.max(poly,axis=0)).astype(int)+pad+1,shape[:2][::-1])
    return int(l),int(t),int(r),int(b)


def cell_agreement(gray,quad,marker):
    """Check a projected code against the cells that remain in the image."""
    transform=cv.getPerspectiveTransform(UNIT,quad)
    cells=np.array([[(x+.5)/6,(y+.5)/6] for y in range(6) for x in range(6)])
    xy=project(transform,cells)
    if not np.isfinite(xy).all():
        return False,0
    x,y=np.rint(xy).astype(int).T
    good=(x>=2)&(y>=2)&(x<gray.shape[1]-2)&(y<gray.shape[0]-2)
    n=good.sum()
    bits=DICTIONARY.generateImageMarker(int(marker),6).ravel()>0
    if n < 5 or not (bits&good).any() or not ((~bits)&good).any():
        return False,int(n)
    level=gray[y[good],x[good]].astype(float)
    known=bits[good]
    low,high=np.median(level[~known]),np.median(level[known])
    if high-low < 37:
        return False,int(n)
    agreement=np.mean((level>(high+low)/2)==known)
    return bool(agreement>=.79),int(n)


def cloth_or_flat(image, hard, material, painted):
    """Reconstruct the local photometry using the photographed surrounding surface."""
    current=image.astype(np.float32)
    if material=='texture' and painted is not None:
        return painted.astype(np.float32)
    distance=cv.distanceTransform(np.uint8(hard==0),cv.DIST_L2,5)
    donor=(distance>=3)&(distance<=19)&(hard==0)
    if painted is None:
        painted=np.zeros_like(image)
    h,w=hard.shape
    yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    X=(xx-(w-1)/2)/max(12,w/2)
    Y=(yy-(h-1)/2)/max(12,h/2)
    features=np.stack((np.ones_like(X),X,Y),axis=2)
    pixels=current[donor]
    if len(pixels)<14:
        return cv.inpaint(image,hard,5,cv.INPAINT_TELEA).astype(np.float32)
    hsv=cv.cvtColor(image,cv.COLOR_BGR2HSV)[donor]
    if material=='yellow':
        preferred=(hsv[:,0]>=12)&(hsv[:,0]<=46)&(hsv[:,1]>55)&(hsv[:,2]>59)
    elif material=='white':
        preferred=(hsv[:,2]>132)&(hsv[:,1]<90)
    elif material=='green':
        preferred=(hsv[:,0]>=37)&(hsv[:,0]<=102)&(hsv[:,1]>42)&(hsv[:,2]>35)
    else:
        preferred=hsv[:,2]>40
    if preferred.sum()>23:
        pixels=pixels[preferred]
        used=features[donor][preferred]
    else:
        used=features[donor]
    median=np.median(pixels,axis=0)
    err=np.linalg.norm(pixels-median,axis=1)
    active=err < max(20,np.percentile(err,62))
    ridge=np.diag([.02,max(6,len(pixels)*.015),max(6,len(pixels)*.015)])
    beta=np.zeros((3,3))
    for _ in range(2):
        # Avoid extrapolating a steep gradient from a narrow donor strip.
        inp=used[active]
        beta=np.linalg.solve(inp.T@inp+ridge,inp.T@pixels[active])
        beta[0]=np.clip(beta[0],median-16,median+16)
        beta[1:]=np.clip(beta[1:],-36,36)
        err=np.linalg.norm(used@beta-pixels,axis=1)
        active=err < max(12,np.percentile(err,64))
    color=features@beta
    if material in ('clear','white','yellow','blue'):
        # A weak boundary-guided term retains gradual transmitted lighting.
        smoother=cv.inpaint(cv.GaussianBlur(image,(3,3),.63),hard,4,cv.INPAINT_NS)
        delta=np.clip(smoother.astype(np.float32)-color,-24,24)
        color += (.36 if material=='clear' else .22)*delta
    return color


def gate_foreground(live, expected, alpha):
    """Protect connected structures crossing into a repair polygon."""
    if expected is None:
        return np.ones(alpha.shape,np.float32)
    active=alpha>.08
    ref=expected.astype(np.float32)
    cur=live.astype(np.float32)
    difference=cv.absdiff(cv.GaussianBlur(cur,(5,5),.8),cv.GaussianBlur(ref,(5,5),.8)).mean(2)
    gate=cv.morphologyEx(np.uint8(difference>46),cv.MORPH_OPEN,np.ones((5,5),np.uint8))
    gate=cv.morphologyEx(gate,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,labels,stats,_=cv.connectedComponentsWithStats(gate)
    boundary=(cv.dilate(np.uint8(active),np.ones((9,9),np.uint8))>0)&~active
    connected=np.unique(labels[boundary])
    selected=[i for i in connected if i and stats[i,cv.CC_STAT_AREA]>40]
    if not selected:
        return np.ones(alpha.shape,np.float32)
    preserve=np.isin(labels,selected).astype(np.uint8)
    preserve=cv.dilate(preserve,np.ones((3,3),np.uint8))
    return 1-cv.GaussianBlur(preserve.astype(np.float32),(3,3),.5)


def sample_foreground_color(crop, alpha, hint):
    if hint != 'cold':
        return alpha
    hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
    blue=(hsv[:,:,0]>=82)&(hsv[:,:,0]<=128)&(hsv[:,:,1]>=27)&(hsv[:,:,2]>=54)
    dim=blue&(hsv[:,:,2]<165)
    kept=cv.morphologyEx(dim.astype(np.uint8),cv.MORPH_OPEN,np.ones((4,4),np.uint8))
    kept=cv.dilate(kept,np.ones((3,3),np.uint8))
    return alpha*(1.-cv.GaussianBlur(kept.astype(np.float32),(3,3),.62))


class Reference:
    """Local surface example. Polygons describe paper extents, including clipped corners."""
    def __init__(self, source, spec, features):
        self.spec=spec
        self.name=spec['name']
        self.material=spec.get('material','flat')
        self.start,self.end=spec.get('range',[0,float('inf')])
        self.frame=image_at(source,spec['time'])
        self.gray=cv.cvtColor(self.frame,cv.COLOR_BGR2GRAY)
        self.polys=[np.float32(p) for p in spec['polygons']]
        self.support=np.float32(spec.get('support',cv.convexHull(np.concatenate(self.polys)).reshape(-1,2)))
        self.hard=outline(self.gray.shape,self.polys)
        self.tracking=outline(self.gray.shape,[self.support])
        self.kp,self.desc=features.detectAndCompute(self.gray,self.tracking)
        self.xy=np.float32([k.pt for k in self.kp])
        self.marker=int(spec['anchor_id']) if 'anchor_id' in spec else None
        self.anchor=np.float32(spec['anchor']) if 'anchor' in spec else None
        self.last=None
        self.last_index=-10
        self.prepared=spec.get('_prepared')
        self.raw_texture=None
        self.gain=None
        self.gain_index=None
        if self.prepared is not None:
            self.raw_texture=self.prepared

    def enabled(self,time):
        return self.start <= time <= self.end

    def plausible(self,matrix,frame_shape,relaxed=False):
        if matrix is None or not np.isfinite(matrix).all():
            return False
        src=np.concatenate(self.polys)
        dst=project(matrix,src)
        if not np.isfinite(dst).all():
            return False
        norms=np.linalg.norm(np.diff(dst,axis=0),axis=1)
        if norms.max()>max(frame_shape)*2.8:
            return False
        good=[]
        for p in self.polys:
            q=project(matrix,p)
            scale=abs(cv.contourArea(q))/max(1,abs(cv.contourArea(p)))
            if not cv.isContourConvex(q) or not (.10<scale<8.5):
                return False
            good.append(q)
        if not relaxed:
            x,y,w,h=cv.boundingRect(np.concatenate(good))
            if x+w<0 or y+h<0 or x>=frame_shape[1] or y>=frame_shape[0]:
                return False
        return True

    def direct(self,gray,observed):
        candidates=[]
        if self.marker is not None and self.anchor is not None:
            for label,q in observed:
                if label!=self.marker:
                    continue
                trial=cv.getPerspectiveTransform(self.anchor,q)
                if self.plausible(trial,gray.shape):
                    similarity=normalized_match(self.gray,gray,trial,self.tracking)
                    if similarity>.41:
                        candidates.append((similarity+.12,trial))
        value=normalized_match(self.gray,gray,np.eye(3),self.tracking)
        if value>.70:
            candidates.append((value,np.eye(3)))
        return candidates

    def align(self,gray,index,previous,observed,features,matcher):
        best=self.direct(gray,observed)
        if not best and self.spec.get('stationary_clip',False):
            x,y,w,h=cv.boundingRect(self.tracking)
            a=self.gray[y:y+h,x:x+w].astype(np.float32)
            b=gray[y:y+h,x:x+w].astype(np.float32)
            window=cv.createHanningWindow((w,h),cv.CV_32F)
            (dx,dy),confidence=cv.phaseCorrelate(a,b,window)
            if confidence>.17 and max(abs(dx),abs(dy))<29:
                H=np.float64([[1,0,dx],[0,1,dy],[0,0,1]])
                rating=normalized_match(self.gray,gray,H,self.tracking)
                if rating>.45:
                    best.append((rating+.10,H))
        if self.last is not None and index-self.last_index<=12:
            repeat_score=normalized_match(self.gray,gray,self.last,self.tracking)
            if repeat_score>.64 and self.plausible(self.last,gray.shape):
                best.append((repeat_score-.02,self.last))
        if previous is not None and self.last_index==index-1:
            support=project(self.last,self.support)
            mask=outline(gray.shape,[support])
            pts=cv.goodFeaturesToTrack(previous,85,.015,6,mask=mask)
            if pts is not None and len(pts)>=5:
                forward,valid,_=cv.calcOpticalFlowPyrLK(previous,gray,pts,None,winSize=(19,19),maxLevel=3)
                reverse,back,_=cv.calcOpticalFlowPyrLK(gray,previous,forward,None,winSize=(19,19),maxLevel=3)
                good=valid.ravel().astype(bool)&back.ravel().astype(bool)
                good &= np.linalg.norm(pts-reverse,axis=2).ravel()<1.4
                if good.sum()>=5:
                    affine,inside=cv.estimateAffinePartial2D(pts[good],forward[good],method=cv.RANSAC,ransacReprojThreshold=2.1)
                    if affine is not None and inside.sum()>=5:
                        trial=np.vstack([affine,[0,0,1]]) @ self.last
                        if self.plausible(trial,gray.shape):
                            sim=normalized_match(self.gray,gray,trial,self.tracking)
                            if sim>.40:
                                best.append((sim+.035,trial))
        if not best or max(t[0] for t in best)<.76:
            curr_kp,curr_desc=features()
            if self.desc is not None and curr_desc is not None and len(curr_desc)>2:
                matches=matcher.knnMatch(self.desc,curr_desc,k=2)
                pairs=[m for m,n in matches if m.distance<.74*n.distance]
                if len(pairs)>=7:
                    p=self.xy[[m.queryIdx for m in pairs]]
                    q=np.float32([curr_kp[m.trainIdx].pt for m in pairs])
                    if len(pairs)>9:
                        transform,inlier=cv.findHomography(p,q,cv.RANSAC,2.8,maxIters=350)
                    else:
                        affine,inlier=cv.estimateAffinePartial2D(p,q,method=cv.RANSAC,ransacReprojThreshold=2.6)
                        transform=None if affine is None else np.vstack([affine,[0,0,1]])
                    if inlier is not None and inlier.sum()>=max(6,len(pairs)*.43) and self.plausible(transform,gray.shape):
                        similarity=normalized_match(self.gray,gray,transform,self.tracking)
                        if similarity>.35:
                            best.append((similarity+.045,transform))
        if not best:
            return None
        score,matrix=max(best,key=lambda item:item[0])
        if self.last_index==index-1:
            pivot=self.support
            a=project(matrix,pivot)
            b=project(self.last,pivot)
            if np.max(np.linalg.norm(a-b,axis=1))<5:
                affine,_=cv.estimateAffinePartial2D(a,.78*a+.22*b,method=cv.LMEDS)
                if affine is not None:
                    matrix=np.vstack([affine,[0,0,1]]) @ matrix
        self.last=matrix
        self.last_index=index
        return score,matrix

    def render(self,current,matrix):
        polys=[project(matrix,p) for p in self.polys]
        l,t,r,b=polygon_bounds(np.concatenate(polys),current.shape,23)
        if l>=r or t>=b:
            return None
        crop=current[t:b,l:r]
        shift=np.float64([[1,0,-l],[0,1,-t],[0,0,1]]) @ matrix
        shape=(b-t,r-l)
        hard=cv.warpPerspective(self.hard,shift,shape[::-1],flags=cv.INTER_NEAREST)
        # Rasterize projected polygons explicitly to cover the portion of
        # the label that was off-screen in the annotated reference.
        for poly in polys:
            cv.fillPoly(hard,[np.rint(poly-[l,t]).astype(np.int32)],255)
        if not hard.any():
            return None
        expanded=cv.dilate(hard,np.ones((5,5),np.uint8))
        alpha=np.clip(cv.distanceTransform(expanded,cv.DIST_L2,5)/3.,0,1)
        expected=cv.warpPerspective(self.frame,shift,shape[::-1],borderMode=cv.BORDER_REPLICATE)
        if self.raw_texture is not None:
            repaired=cv.warpPerspective(self.raw_texture,shift,shape[::-1],borderMode=cv.BORDER_REPLICATE).astype(np.float32)
            collar=(cv.dilate(hard,np.ones((13,13),np.uint8))>0)&(expanded==0)
            if self.material=='green':
                color=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
                collar &= (color[:,:,0]>32)&(color[:,:,0]<104)&(color[:,:,1]>45)
            if collar.sum()>18:
                offset=np.median(crop[collar].astype(np.float32)-expected[collar],axis=0)
                measurement=np.clip(offset,-19,19)
                expired=self.gain_index is None or self.last_index-self.gain_index>5
                self.gain=measurement if expired else .17*measurement+.83*self.gain
                self.gain_index=self.last_index
                repaired += self.gain
        else:
            repaired=cloth_or_flat(crop,hard,self.material,None)
            if self.material=='yellow' and self.spec.get('stabilize',False):
                seed=cv.warpPerspective(self.initial_patch,shift,shape[::-1],borderMode=cv.BORDER_REPLICATE).astype(np.float32)
                delta=np.median(repaired[hard>0]-seed[hard>0],axis=0)
                delta=np.clip(delta,-16,16)
                self.gain=delta if self.gain is None else .08*delta+.92*self.gain
                repaired=seed+self.gain
        foreground=self.spec.get('foreground')
        if foreground is not None:
            foreground=outline(alpha.shape,[np.float32(foreground)-[l,t]])>0
            alpha[foreground]=0
        if self.spec.get('protect',False):
            alpha *= gate_foreground(crop,expected,alpha)
        alpha=sample_foreground_color(crop,alpha,self.spec.get('foreground_color'))
        if self.material=='yellow':
            # The projected paper footprint can cross a holder's silhouette.
            # A yellow/black/white sticker lies in the coherent neighborhood
            # of the yellow facet, not on adjacent neutral tablecloth.
            hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
            support=((hsv[:,:,0]>=14)&(hsv[:,:,0]<=45)&(hsv[:,:,1]>47))
            neutral=(hsv[:,:,1]<59)&(hsv[:,:,2]>58)
            outer=(cv.dilate(hard,np.ones((9,9),np.uint8))>0)&(hard==0)
            neutral_edge=cv.dilate(np.uint8(neutral & outer),np.ones((3,3),np.uint8))>0
            alpha[neutral_edge & ~support & (alpha<.80)]=0
        if self.material=='green':
            # A darker green under the paper is safe to recolor. A pale
            # pipette crossing the rim is only protected where it disagrees
            # with the texture in the unmasked reference.
            hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
            generated=cv.cvtColor(np.clip(repaired,0,255).astype(np.uint8),cv.COLOR_BGR2HSV)
            unwarranted=(generated[:,:,1]<31)&(hsv[:,:,1]>50)&(hsv[:,:,0]>=38)&(hsv[:,:,0]<=105)
            alpha[unwarranted]=0
        return l,t,r,b,alpha,repaired,polys


def normalized_match(ref, current, matrix, mask):
    x,y,w,h=cv.boundingRect(mask)
    if w<3 or h<3:
        return 0.
    sx=max(1,int(np.ceil(w/145)))
    sy=max(1,int(np.ceil(h/145)))
    yy,xx=np.mgrid[y:y+h:sy,x:x+w:sx].astype(np.float32)
    points=project(matrix,np.stack((xx,yy),axis=-1)).reshape(*xx.shape,2)
    mx,my=points[:,:,0],points[:,:,1]
    a=ref[y:y+h:sy,x:x+w:sx]
    valid=(mask[y:y+h:sy,x:x+w:sx]>0)&(mx>=1)&(my>=1)&(mx<current.shape[1]-1)&(my<current.shape[0]-1)
    if valid.sum() < max(76,.17*(mask[y:y+h:sy,x:x+w:sx]>0).sum()):
        return 0.
    b=cv.remap(current,mx,my,cv.INTER_LINEAR)
    u,v=a[valid].astype(float),b[valid].astype(float)
    u-=u.mean()
    v-=v.mean()
    return float(u@v/max(1,np.linalg.norm(u)*np.linalg.norm(v)))


def marker_polygon(corners, expansion=.13):
    matrix=cv.getPerspectiveTransform(UNIT,corners)
    a=expansion
    return project(matrix,[[-a,-a],[1+a,-a],[1+a,1+a],[-a,1+a]])


def pixel_mask_replace(image, canvas, polys, material, occupied=None):
    l,t,r,b=polygon_bounds(np.concatenate(polys),image.shape,23)
    if l>=r or t>=b:
        return False
    roi=np.s_[t:b,l:r]
    hard=outline((b-t,r-l),[p-[l,t] for p in polys])
    if not hard.any():
        return False
    alpha=np.clip(cv.distanceTransform(cv.dilate(hard,np.ones((5,5),np.uint8)),cv.DIST_L2,5)/2.8,0,1)
    if occupied is not None:
        alpha *= ~occupied[t:b,l:r].astype(bool)
    img=image[roi]
    patch=cloth_or_flat(img,hard,material,None)
    valid=alpha>0
    dst=canvas[roi]
    a=alpha[valid,None]
    dst[valid]=np.clip(np.rint(dst[valid]*(1-a)+patch[valid]*a),0,255)
    return True


def green_preparation(frame,anchor,spec):
    """Create a stationary atlas from visible columns of the same green lid."""
    ref_to_uv=cv.getPerspectiveTransform(anchor[[2,3,0,1]],np.float32([[80,70],[240,70],[240,230],[80,230]]))
    w,h=440,324
    rect=cv.warpPerspective(frame,ref_to_uv,(w,h))
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    period=float(spec.get('green_period',48.2))
    start=float(spec.get('green_donor_x',281.))
    phase=np.mod(xx-start,period)
    x1=start+phase
    x2=x1+period
    a=cv.remap(rect,x1,yy,cv.INTER_LINEAR).astype(np.float32)
    b=cv.remap(rect,x2,yy,cv.INTER_LINEAR).astype(np.float32)
    mixed=np.clip((phase-period*.70)/(period*.24),0,1)[...,None]
    texture=np.clip(np.rint(a*(1-mixed)+b*mixed),0,255).astype(np.uint8)
    # Outside the plate, a rectified sample can be off-image. Detect this
    # before projecting and use the closest reliable row of the donor.
    weak=np.max(texture,axis=2)<25
    if np.any(weak):
        source_rgb=np.where(weak[...,None],0,texture)
        texture=cv.inpaint(source_rgb,weak.astype(np.uint8),3,cv.INPAINT_NS)
    patch=cv.warpPerspective(texture,np.linalg.inv(ref_to_uv),frame.shape[:2][::-1],borderMode=cv.BORDER_REPLICATE)
    return patch


def repeat_texture(image,mask,periods,material):
    """Sample clean donor pixels along lattice vectors until the paper is cleared."""
    h,w=mask.shape
    y,x=np.mgrid[:h,:w].astype(np.float32)
    patch=image.copy()
    target=mask>0
    distance=cv.distanceTransform(np.uint8(~target),cv.DIST_L2,5)
    for dx,dy in periods:
        for turn in range(1,8):
            sx,sy=x+dx*turn,y+dy*turn
            possible=target&(sx>=0)&(sx<w-1)&(sy>=0)&(sy<h-1)
            if not possible.any():
                break
            donor=cv.remap(distance,sx,sy,cv.INTER_LINEAR)
            valid=possible&(donor>2.0)
            if not valid.any():
                continue
            sample=cv.remap(image,sx,sy,cv.INTER_LINEAR)
            if material=='green':
                hsv=cv.cvtColor(sample,cv.COLOR_BGR2HSV)
                valid &=(hsv[:,:,0]>37)&(hsv[:,:,0]<105)&(hsv[:,:,1]>43)
            patch[valid]=sample[valid]
            target[valid]=False
            if not target.any():
                return patch,target
    return patch,target


def prepare_reference(source,spec,sift,finder,base):
    spec=dict(spec)
    initial=image_at(source,spec['time'])
    if 'painted_frame' in spec:
        painted=cv.imread(str(base/spec['painted_frame']))
        if painted is None or painted.shape!=initial.shape:
            raise ValueError(f"A painted frame must match the size of {spec['name']}")
        spec['_prepared']=painted
    if 'anchor_id' in spec:
        matches=find_tags(cv.cvtColor(initial,cv.COLOR_BGR2GRAY),finder,{spec['anchor_id']})
        center=np.float32(spec['anchor_center'])
        nearest=min(matches,key=lambda tag:np.linalg.norm(center-tag[1].mean(0)),default=None)
        if nearest is not None and np.linalg.norm(center-nearest[1].mean(0))<43:
            spec['anchor']=nearest[1]
    if spec.get('texture_anchor'):
        if 'anchor' not in spec:
            raise ValueError(f'Cannot calibrate repeating pattern for {spec["name"]}')
        H=cv.getPerspectiveTransform(spec['anchor'][[2,3,0,1]],np.float32([[80,70],[240,70],[240,230],[80,230]]))
        spec['polygons']=[project(np.linalg.inv(H),[(58,46),(267,46),(268,254),(58,254)]).tolist()]
        spec['_prepared']=green_preparation(initial,spec['anchor'],spec)
    elif 'periods' in spec:
        mask=outline(initial.shape[:2],spec['polygons'])
        repeated,missing=repeat_texture(initial,mask,spec['periods'],spec['material'])
        l,t,r,b=polygon_bounds(np.concatenate(spec['polygons']),initial.shape,25)
        roi=np.s_[t:b,l:r]
        if missing.any() and l<r and t<b:
            flat=cloth_or_flat(initial[roi],mask[roi],spec['material'],None)
            repeated[roi][missing[roi]]=np.clip(np.rint(flat[missing[roi]]),0,255).astype(np.uint8)
        spec['_prepared']=repeated
    elif 'texture_axis' in spec:
        mask=outline(initial.shape[:2],spec['polygons'])
        dx,dy=spec['texture_axis']
        source_x,source_y=np.meshgrid(np.arange(initial.shape[1],dtype=np.float32),np.arange(initial.shape[0],dtype=np.float32))
        copied=cv.remap(initial,source_x+dx,source_y+dy,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        donor=cv.remap(mask,source_x+dx,source_y+dy,cv.INTER_NEAREST,borderMode=cv.BORDER_CONSTANT,borderValue=255)
        safe=(donor==0)&(source_x+dx>=0)&(source_y+dy>=0)&(source_x+dx<initial.shape[1]-1)&(source_y+dy<initial.shape[0]-1)
        l,t,r,b=polygon_bounds(np.concatenate(spec['polygons']),initial.shape,25)
        roi=np.s_[t:b,l:r]
        if l<r and t<b:
            result=initial.copy()
            rough=cloth_or_flat(initial[roi],mask[roi],spec['material'],None)
            if spec['material']=='green':
                hsv=cv.cvtColor(copied,cv.COLOR_BGR2HSV)
                safe &= (hsv[:,:,0]>37)&(hsv[:,:,0]<105)&(hsv[:,:,1]>46)
                weight=.91
            else:
                weight=.40
            rough[safe[roi]]=(1-weight)*rough[safe[roi]]+weight*copied[roi][safe[roi]]
            result[roi][mask[roi]>0]=np.clip(np.rint(rough[mask[roi]>0]),0,255).astype(np.uint8)
            spec['_prepared']=result
    reference=Reference(source,spec,sift)
    if spec.get('stabilize'):
        rect=polygon_bounds(np.concatenate(spec['polygons']),initial.shape,25)
        l,t,r,b=rect
        region=np.s_[t:b,l:r]
        material=spec['material']
        mask=outline(initial.shape[:2],spec['polygons'])
        patch=cloth_or_flat(initial[region],mask[region],material,None)
        reference.initial_patch=initial.copy()
        reference.initial_patch[region]=np.clip(np.rint(patch),0,255).astype(np.uint8)
    return reference


def classify_surface(frame, polygon):
    l,t,r,b=polygon_bounds(polygon,frame.shape,15)
    if r-l<4 or b-t<4:
        return 'flat'
    mask=outline((b-t,r-l),[polygon-[l,t]])
    collar=(cv.dilate(mask,np.ones((17,17),np.uint8))>0)&(mask==0)
    pixels=cv.cvtColor(frame[t:b,l:r],cv.COLOR_BGR2HSV)[collar]
    if not len(pixels):
        return 'flat'
    h,s,v=pixels.T
    if np.mean((h>=12)&(h<=46)&(s>75)&(v>65))>.20:
        return 'yellow'
    if np.mean((h>37)&(h<107)&(s>55)&(v>50))>.23:
        return 'green'
    if np.mean((s<69)&(v>167))>.46:
        return 'white'
    return 'clear'


def wrist_processor(source, config, allowed, base, report):
    finder=make_detector()
    sift=cv.SIFT_create(nfeatures=700,contrastThreshold=.017)
    matcher=cv.BFMatcher(cv.NORM_L2)
    references=[prepare_reference(source,spec,sift,finder,base) for spec in config.get('references',[])]
    previous=None
    prior=[]
    scan_path=config.get('scan_cache')
    cached=json.loads((base/scan_path).read_text()) if scan_path else None
    hist=Counter()
    stats={'references':hist,'rendered_frames':0,'decoded_frames':0,
           'frames_with_repairs_without_decode':0,'frames_with_partial_evidence':0}
    def process(index,time,frame):
        nonlocal previous,prior
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        cached_hit=None if cached is None else cached.get(str(index))
        if cached_hit is not None:
            observed=[(mid,np.float32(q)) for mid,q in cached_hit]
        else:
            observed=find_tags(gray,finder,allowed,variants=index%4==0)
        detections=[(mid,q,False) for mid,q in observed]
        # In between decodes, preserve marker orientation using a local
        # forward/backward flow estimate. Keep tracks only while cells agree.
        if previous is not None:
            for mid,quad,age in prior:
                if age>=11 or any(np.linalg.norm(quad.mean(0)-q.mean(0))<32 for m,q in observed if m==mid):
                    continue
                poly=np.rint(marker_polygon(quad,.16)).astype(np.int32)
                points=cv.goodFeaturesToTrack(previous,45,.012,5,mask=outline(gray.shape,[poly]))
                if points is None or len(points)<5:
                    continue
                moved,ok,_=cv.calcOpticalFlowPyrLK(previous,gray,points,None,winSize=(23,23),maxLevel=3)
                if moved is None:
                    continue
                back,rv,_=cv.calcOpticalFlowPyrLK(gray,previous,moved,None,winSize=(23,23),maxLevel=3)
                if back is None:
                    continue
                valid=(ok.ravel()>0)&(rv.ravel()>0)&(np.linalg.norm(back-points,axis=(1,2))<1.3)
                if valid.sum()<5:
                    continue
                motion,inliers=cv.estimateAffinePartial2D(points[valid],moved[valid],method=cv.RANSAC,ransacReprojThreshold=2.2)
                if motion is None or inliers.sum()<5:
                    continue
                q=cv.transform(quad[None],motion)[0]
                agrees,n=cell_agreement(gray,q,mid)
                if agrees and not any(np.linalg.norm(q.mean(0)-other.mean(0))<12 for _,other,_ in detections):
                    detections.append((mid,q,True))
        all_observed=[(m,q) for m,q,_ in detections]
        combined_features=None
        def all_features():
            nonlocal combined_features
            if combined_features is None:
                combined_features=sift.detectAndCompute(gray,None)
            return combined_features

        # Prefer the accurately registered texture when surfaces overlap.
        candidates=[]
        for reference in references:
            if not reference.enabled(time):
                continue
            proposal=reference.align(gray,index,previous,all_observed,all_features,matcher)
            if proposal is None:
                continue
            score,H=proposal
            if score<.58:
                continue
            minimum=reference.spec.get('min_texture_score',.78)
            if reference.spec.get('texture_anchor') and score<minimum:
                # The green atlas spans distinct materials near the edge of
                # the frame. A weak feature fit there can pick a different row.
                continue
            rank=score + (.20 if reference.raw_texture is not None else 0)
            candidates.append((rank,reference,H))
        occupied=np.zeros(gray.shape,np.uint8)
        canvas=frame.copy()
        applied=False
        for score,reference,H in sorted(candidates,key=lambda item:item[0],reverse=True):
            tile=reference.render(frame,H)
            if tile is None:
                continue
            l,t,r,b,alpha,repaired,polys=tile
            target=canvas[t:b,l:r]
            box=occupied[t:b,l:r]
            weight=alpha*(box==0)
            affected=weight>.02
            if not affected.any():
                continue
            a=weight[affected,None]
            target[affected]=np.clip(np.rint(target[affected]*(1-a)+repaired[affected]*a),0,255)
            box[affected]=1
            hist[reference.name]+=1
            applied=True
        for mid,q,propagated in detections:
            poly=marker_polygon(q,.15)
            if not np.isfinite(poly).all() or not cv.isContourConvex(poly):
                continue
            center=np.rint(q.mean(0)).astype(int)
            x,y=np.clip(center,[0,0],[gray.shape[1]-1,gray.shape[0]-1])
            if occupied[y,x]:
                l,t,r,b=polygon_bounds(poly,gray.shape)
                if l<r and t<b:
                    test=outline((b-t,r-l),[poly-[l,t]])>0
                    if test.any() and np.mean(occupied[t:b,l:r][test])>.83:
                        continue
            surface=classify_surface(frame,poly)
            if surface=='green' and mid not in config.get('green_ids',[5]):
                surface='clear'
            # Fill an uncovered edge with a local donor. Keep the atlas
            # texture as the primary sample wherever it already covers it.
            if pixel_mask_replace(frame,canvas,[poly],surface,occupied):
                hist[f'local-{surface}']+=1
                applied=True
        stats['rendered_frames']+=int(applied)
        stats['decoded_frames']+=int(bool(observed))
        stats['frames_with_repairs_without_decode']+=int(applied and not observed)
        stats['frames_with_partial_evidence']+=int(any(flag for _,_,flag in detections))
        old=prior
        prior=[(mid,q,1+min((a for mm,qq,a in old if mm==mid and np.linalg.norm(qq.mean(0)-q.mean(0))<55),default=0)
                if flag else 0) for mid,q,flag in detections]
        previous=gray
        return canvas
    report.update(stats)
    def wrapped(index,time,frame):
        retval=process(index,time,frame)
        report.update(stats)
        return retval
    return wrapped


def audit(source, target, output, step, ids):
    """Verify frame count and PTS, and locate possible repair artifacts."""
    detector=make_detector()
    samples=0
    count=0
    matching=0
    residuals=[]
    proposals=[]
    changed=[]
    previous=None
    for index,((input_frame,raw),(out_frame,repaired)) in enumerate(zip(decode(source),decode(target),strict=True)):
        if raw.shape!=repaired.shape:
            raise ValueError('Output geometry differs from input')
        matching += int(input_frame.pts*input_frame.time_base == out_frame.pts*out_frame.time_base)
        count += 1
        if index%step:
            continue
        samples+=1
        gray=cv.cvtColor(repaired,cv.COLOR_BGR2GRAY)
        for marker,quad in find_tags(gray,detector,ids,variants=False):
            consistent,n=cell_agreement(gray,quad,marker)
            if consistent and n>=30:
                residuals.append({'frame':index,'time':input_frame.time,'id':marker,
                                  'center_xy':quad.mean(0).round(1).tolist()})
        changes=cv.absdiff(raw,repaired).max(2)
        changed.append(float((changes>24).mean()))
        a=cv.resize(cv.cvtColor(raw,cv.COLOR_BGR2GRAY),(212,120),interpolation=cv.INTER_AREA)
        b=cv.resize(gray,(212,120),interpolation=cv.INTER_AREA)
        if previous is not None:
            old_input,old_output=previous
            stationary=cv.absdiff(old_input,a)<3
            jump=cv.absdiff(old_output,b)>12
            ratio=(stationary&jump).sum()/max(1,stationary.sum())
            if ratio>.002:
                proposals.append((float(ratio),index,input_frame.time))
        previous=(a,b)
    report={
        'source':str(source),'output':str(target),'frames':count,'matching_pts':matching,
        'sample_interval_frames':step,'samples':samples,'decoded_candidates':residuals,
        'changed_area_over_24_median':float(np.median(changed)),
        'changed_area_over_24_p95':float(np.percentile(changed,95)),
        'temporal_review_candidates':sorted(proposals,reverse=True)[:50],
    }
    save_json(output,report)
    print(f'{Path(source).name}: {matching}/{count} timestamps, {len(residuals)} decoded candidates',flush=True)


def process_view(name, source, output, configuration, intervals=(), prior=None):
    base=configuration.parent
    spec=json.loads(configuration.read_text())
    config=spec['views'][name]
    ids=spec.get('allowed_ids')
    report={}
    if config['kind']=='static':
        process=static_processor(source,config,base)
    elif config['kind']=='wrist':
        process=wrist_processor(source,config,None if ids is None else set(ids),base,report)
    else:
        raise ValueError(f'Unsupported view {config["kind"]}')
    count=render(source,output,process,intervals,prior)
    report.update({'source':str(source),'output':str(output),'frames':count,'kind':config['kind']})
    if intervals:
        report['updated_intervals_seconds']=intervals
        report['repair_counts_scope']='updated intervals only'
    save_json(output.with_suffix('.json'),report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest='action',required=True)
    s=actions.add_parser('scan')
    s.add_argument('input',type=Path)
    s.add_argument('output',type=Path)
    s.add_argument('--step',type=int,default=2)
    s.add_argument('--ids',type=int,nargs='+')
    d=actions.add_parser('draft')
    d.add_argument('input',type=Path)
    d.add_argument('output',type=Path)
    d.add_argument('--preview',type=Path)
    d.add_argument('--every',type=float,default=5)
    d.add_argument('--ids',type=int,nargs='+')
    q=actions.add_parser('audit')
    q.add_argument('input',type=Path)
    q.add_argument('repaired',type=Path)
    q.add_argument('report',type=Path)
    q.add_argument('--step',type=int,default=4)
    q.add_argument('--ids',type=int,nargs='+')
    v=actions.add_parser('view')
    v.add_argument('view',choices=['ego','left_wrist','right_wrist'])
    v.add_argument('input',type=Path)
    v.add_argument('output',type=Path)
    v.add_argument('--config',type=Path,required=True)
    v.add_argument('--prior',type=Path)
    v.add_argument('--interval',type=float,nargs=2,action='append',default=[])
    g=actions.add_parser('group')
    g.add_argument('--ego',type=Path,required=True)
    g.add_argument('--left-wrist',type=Path,required=True)
    g.add_argument('--right-wrist',type=Path,required=True)
    g.add_argument('--config',type=Path,required=True)
    g.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.action=='view' and (bool(args.interval)!=bool(args.prior)
            or any(start<0 or end<start for start,end in args.interval)):
        p.error('--interval requires --prior and a valid start/end in seconds')
    if args.action=='draft':
        if not np.isfinite(args.every) or args.every<=0:
            p.error('--every must be positive')
        draft_references(args.input,args.output,args.preview,args.ids,args.every)
    elif args.action in ('scan','audit'):
        if args.step<1:
            p.error('--step must be at least 1')
        if args.action=='scan':
            scan(args.input,args.output,args.step,args.ids)
        else:
            audit(args.input,args.repaired,args.report,args.step,args.ids)
    elif args.action=='view':
        process_view(args.view,args.input,args.output,args.config,args.interval,args.prior)
    else:
        for name in ('ego','left_wrist','right_wrist'):
            process_view(name,getattr(args,name),args.output/f'{name}_repaired.mp4',args.config)


if __name__=='__main__':
    main()
