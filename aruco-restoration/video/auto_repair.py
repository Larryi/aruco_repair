"""Track physical ArUco paper in image space and repair each surface locally."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np

import repair_group as rg

# The marker coordinate system puts the black border inside [0, 1].
SIDE = 96
MARGIN = 32
UV_SIZE = SIDE+2*MARGIN
TO_UV = np.float32([[SIDE,0,MARGIN],[0,SIDE,MARGIN],[0,0,1]])
FROM_UV = np.linalg.inv(TO_UV)
K3 = cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
K5 = cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
CELLS = np.float32([((x+.5)/6,(y+.5)/6) for y in range(6) for x in range(6)])
MARGIN_CELLS = np.float32([(u,v) for k in (.16,.33,.50,.67,.84)
                           for u,v in ((k,-.065),(k,1.065),(-.065,k),(1.065,k))])
BITS = [rg.DICTIONARY.generateImageMarker(mid,6).ravel()>0 for mid in range(50)]
U, V = np.meshgrid((np.arange(UV_SIZE)-MARGIN)/SIDE,(np.arange(UV_SIZE)-MARGIN)/SIDE)
CENTER = (slice(MARGIN,MARGIN+SIDE),)*2


def scan_key(source,ids):
    info=source.stat()
    digest=hashlib.sha256()
    with source.open('rb') as stream:
        digest.update(stream.read(65536))
        stream.seek(max(0,info.st_size-65536))
        digest.update(stream.read(65536))
    return {'size':info.st_size,'digest':digest.hexdigest(),
            'allowed_ids':sorted(ids) if ids is not None else None,'version':2}


def detect(source, ids, path):
    finder = rg.make_detector()
    params = finder.getDetectorParameters()
    params.adaptiveThreshWinSizeMax = 53
    params.minDistanceToBorder = 0
    params.errorCorrectionRate = .70
    finder.setDetectorParameters(params)
    observations = []
    counts = Counter()
    for i, (_, gray) in enumerate(rg.decode(source, gray=True)):
        tags = rg.find_tags(gray, finder, ids, variants=False)
        tags = [(mid,q) for mid,q in tags if code_evidence(gray,q,mid)[0]>=.72]
        if i % 7 == 0:
            enhanced = cv.createCLAHE(2.2, (8,6)).apply(gray)
            for mid, q in rg.find_tags(enhanced, finder, ids, variants=False):
                if (code_evidence(gray,q,mid)[0]>=.72 and
                        not any(overlaps(q,known) for _,known in tags)):
                    tags.append((mid,q))
        observations.append([[mid, q.round(3).tolist()] for mid,q in tags])
        counts.update(mid for mid,_ in tags)
        if (i+1)%1000 == 0:
            print(f'{source.name}: detected through frame {i+1}',flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    record={'key':scan_key(source,ids),'ids':dict(counts),'frames':observations}
    with NamedTemporaryFile('w',dir=path.parent,prefix=path.name+'.',delete=False) as pending:
        temporary=Path(pending.name)
        json.dump(record,pending,separators=(',',':'))
    temporary.replace(path)
    return observations


def overlaps(a,b):
    size = max(8,np.sqrt(min(abs(cv.contourArea(a)),abs(cv.contourArea(b))))*.37)
    return np.linalg.norm(a.mean(0)-b.mean(0)) < size


def material_pixels(image, material):
    h,s,v = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    if material=='yellow':
        return (h>=13)&(h<=47)&(s>60)&(v>53)
    if material=='green':
        return (h>=37)&(h<=105)&(s>48)&(v>35)
    if material=='white':
        return (s<92)&(v>121)
    if material=='blue':
        return (h>=85)&(h<=128)&(s>29)&(v>43)
    return (s<103)&(v>53)


def robust_plane(image, donor, default=None):
    """Fit a surface's color gradient with rejection of foreign materials."""
    h,w = donor.shape
    ys,xs = np.nonzero(donor)
    if len(xs)<22:
        return None
    step = max(1,len(xs)//1400)
    xs,ys = xs[::step],ys[::step]
    yn,xn = np.ogrid[:h,:w]
    design = np.stack((np.ones(len(xs)),xs/w-.5,ys/h-.5),axis=1)
    samples = image[ys,xs].astype(np.float32)
    center = np.median(samples,axis=0) if default is None else default
    residual = np.linalg.norm(samples-center,axis=1)
    ridge = np.diag([.02,len(xs)*.009,len(xs)*.009])
    for _ in range(3):
        keep = residual <= max(9,np.quantile(residual,.69))
        d = design[keep]
        beta = np.linalg.solve(d.T@d+ridge,d.T@samples[keep])
        beta[0] = np.clip(beta[0],center-19,center+19)
        beta[1:] = np.clip(beta[1:],-70,70)
        residual = np.linalg.norm(design@beta-samples,axis=1)
    return (beta[0]+(xn[...,None]/w-.5)*beta[1]+(yn[...,None]/h-.5)*beta[2]).astype(np.float32)


def marker_matrix(q):
    return cv.getPerspectiveTransform(rg.UNIT,q)


def warp_marker(image,q):
    return cv.warpPerspective(image,TO_UV @ np.linalg.inv(marker_matrix(q)),
                              (UV_SIZE,UV_SIZE),borderMode=cv.BORDER_CONSTANT)


def paper_extent(tile):
    """Locate the white backing perimeter outside the black code border."""
    h,s,v = cv.split(cv.cvtColor(tile,cv.COLOR_BGR2HSV))
    margins=[]
    for transpose,flip in ((False,False),(True,False),(False,True),(True,True)):
        levels,sat=(v.T,s.T) if transpose else (v,s)
        if flip:
            levels,sat=levels[::-1],sat[::-1]
        middle=slice(MARGIN+SIDE//6,MARGIN+SIDE*5//6)
        bands=levels[MARGIN-27:MARGIN+12,middle].astype(np.float32)
        saturation=sat[MARGIN-27:MARGIN+12,middle]
        profile=np.median(bands,axis=1)
        bright=np.percentile(profile[7:26],82)
        neutral=np.mean((bands>max(65,bright-33))&(saturation<114),axis=1)
        run=(neutral>.50)&(profile>max(57,bright-36))
        candidates=[]
        for edge in range(4,23):
            if np.mean(run[edge:edge+5])<.66:
                continue
            a,b=np.mean(profile[edge-3:edge]),np.mean(profile[edge:edge+4])
            score=(b-a)+23*(run[edge:edge+4].mean()-run[edge-3:edge].mean())
            candidates.append((score,27-edge))
        score,px=max(candidates,default=(0,13))
        margins.append(float(np.clip(px/SIDE if score>12 else .134,.065,.24)))
    return np.float32(margins)[[1,0,3,2]]


def extent_polygon(q,extent):
    l,t,r,b=extent
    return rg.project(marker_matrix(q),[[-l,-t],[1+r,-t],[1+r,1+b],[-l,1+b]])


def code_evidence(gray,quad,mid,occluder=None):
    known=np.concatenate((BITS[mid],np.ones(len(MARGIN_CELLS),bool)))
    xy=np.rint(rg.project(marker_matrix(quad),np.vstack((CELLS,MARGIN_CELLS)))).astype(int)
    x,y=xy.T
    valid=(x>=1)&(y>=1)&(x<gray.shape[1]-1)&(y<gray.shape[0]-1)
    if occluder is not None:
        valid[valid] &= ~occluder[y[valid],x[valid]]
    white=valid&known
    black=valid&~known
    if white.sum()<2 or black.sum()<3:
        return 0.,None
    values=np.zeros(len(x),np.float32)
    values[valid]=gray[y[valid],x[valid]]
    low=np.quantile(values[black],.27)
    high=np.quantile(values[white],.70)
    if high-low<40:
        return 0.,None
    threshold=(high+low)*.5
    correct_dark=black&(values<threshold)
    correct_light=white&(values>threshold)
    inner=(correct_dark[:36]|correct_light[:36]).sum()
    if correct_dark.sum()<3 or correct_light.sum()<2 or inner<3:
        return 0.,None
    agreement=(.60*correct_dark.sum()/black.sum()
               +.40*correct_light.sum()/white.sum())*min(1.,inner/6)
    return agreement,(xy,correct_dark,correct_light)


def print_signature(image,gray,quad,mid):
    value,signature=code_evidence(gray,quad,mid)
    if signature is None:
        return value,None
    xy,dark,light=signature
    x,y=xy.T
    return value,(np.median(image[y[dark],x[dark]],axis=0),
                  np.median(image[y[light],x[light]],axis=0))


def track_step(previous,gray,moving,observed):
    """A joint LK pass, then independent local homographies for repeated IDs."""
    groups=[]
    points=[]
    for hit in moving:
        edge=np.any((hit.quad<3)|(hit.quad>np.float32(gray.shape[::-1])-4))
        limit=128 if edge and hit.verified else 26
        if hit.age>=limit or any(m==hit.mid and overlaps(q,hit.quad) for m,q in observed):
            continue
        poly=rg.marker_polygon(hit.quad,.29)
        l,t,r,b=rg.polygon_bounds(poly,previous.shape)
        if min(r-l,b-t)<10:
            continue
        mask=rg.outline((b-t,r-l),[poly-[l,t]])
        local=cv.goodFeaturesToTrack(previous[t:b,l:r],38,.016,3,mask=mask)
        if local is not None and len(local)>=5:
            groups.append((hit,len(points),len(points)+len(local)))
            points.extend(local+np.float32([l,t]))
    if not groups:
        return []
    start=np.array(points,np.float32)
    end,status,_=cv.calcOpticalFlowPyrLK(previous,gray,start,None,winSize=(21,21),maxLevel=3)
    if end is None:
        return []
    back,reverse,_=cv.calcOpticalFlowPyrLK(gray,previous,end,None,winSize=(21,21),maxLevel=3)
    if back is None:
        return []
    good=(status.ravel()>0)&(reverse.ravel()>0)&(np.linalg.norm(start-back,axis=(1,2))<1.45)
    valid=[]
    for hit,l,r in groups:
        ok=good[l:r]
        if ok.sum()<5:
            continue
        a=start[l:r,0][ok]
        b=end[l:r,0][ok]
        affine,inside=cv.estimateAffinePartial2D(a,b,method=cv.RANSAC,ransacReprojThreshold=2.05)
        if affine is None or inside.sum()<5:
            continue
        scale=np.hypot(affine[0,0],affine[0,1])
        if not .73<scale<1.37:
            continue
        q=cv.transform(hit.quad[None],affine)[0]
        if not cv.isContourConvex(q) or not np.isfinite(q).all():
            continue
        area=abs(cv.contourArea(q))
        x1,y1,x2,y2=rg.polygon_bounds(q,gray.shape)
        if area<37 or min(x2-x1,y2-y1)<7:
            continue
        # Geometry alone can follow a foreground tool after occlusion.
        # Require the remaining code cells to corroborate the projection.
        evidence,_=code_evidence(gray,q,hit.mid)
        if evidence>=.66 or (hit.age<3 and inside.sum()>=9):
            valid.append(replace(hit,quad=q,age=hit.age+1,verified=evidence>=.66))
    return valid


@dataclass
class Hit:
    mid:int
    quad:np.ndarray
    age:int=0
    verified:bool=True


def advancing(gray,previous,hits,observed):
    tracked=track_step(previous,gray,hits,observed) if previous is not None else []
    return [Hit(mid,q) for mid,q in observed]+tracked


class BufferedTracks:
    """Track in both directions in bounded frame windows."""
    def __init__(self,source,observations,extended=True):
        self.block,self.lookahead=(128,128) if extended else (24,10)
        self.gray_frames=iter(rg.decode(source,gray=True))
        self.observations=observations
        self.queue=deque()
        self.previous=None
        self.current=[]
        self.next_index=0
        self.buffered=[]

    def next_block(self):
        block=self.block
        while len(self.queue)<block+self.lookahead:
            try:
                _,gray=next(self.gray_frames)
            except StopIteration:
                break
            obs=[(m,np.float32(q)) for m,q in self.observations[self.next_index]]
            self.next_index+=1
            self.current=advancing(gray,self.previous,self.current,obs)
            self.previous=gray
            self.queue.append((gray,obs,self.current))
        backward=[]
        next_gray=None
        batch=[]
        for gray,obs,fwd in reversed(self.queue):
            backward=advancing(gray,next_gray,backward,obs)
            next_gray=gray
            nxt=[hit for hit in backward if hit.age and hit.verified and
                 not any(hit.mid==h.mid and overlaps(h.quad,hit.quad) for h in fwd if h.verified)]
            batch.append([hit for hit in fwd if hit.verified]+nxt)
        batch.reverse()
        visible=min(block,len(self.queue))
        for _ in range(visible):
            self.queue.popleft()
        self.buffered.extend(reversed(batch[:visible]))

    def pop(self):
        if not self.buffered:
            self.next_block()
        return self.buffered.pop()


def chroma_cable(image):
    b,g,r=np.moveaxis(image.astype(np.float32),2,0)
    chroma=.64*(r-b)+.36*(r-g)
    orange=(r>96)&(r-g>27)&(r-b>55)
    cable=cv.morphologyEx(np.uint8(orange),cv.MORPH_OPEN,K3)>0
    core=cv.erode(cable.astype(np.uint8),K3)>0
    return chroma,cable,core


def composite(crop,patch,hard,foreground):
    """Copy valid fill and re-matte the orange cable's mixed edge pixels."""
    if not hard.any():
        return np.zeros(hard.shape,bool)
    chroma,cable,core=chroma_cable(crop)
    if (hard&cable).any():
        broad=cv.dilate(cable.astype(np.uint8),K5)>0
        mixed=hard&broad&~core&~foreground
        if mixed.any():
            width=7
            weight=cv.GaussianBlur(core.astype(np.float32),(width,width),2.1)
            rgb=cv.GaussianBlur(crop.astype(np.float32)*core[:,:,None],(width,width),2.1)/np.maximum(weight[:,:,None],.055)
            b,g,r=np.moveaxis(rgb,2,0)
            reference=.64*(r-b)+.36*(r-g)
            a=np.where(weight>.06,np.clip((chroma-17)/np.maximum(43,reference-19),0,1),0)
            patch[mixed]=patch[mixed]*(1-a[mixed,None])+rgb[mixed]*a[mixed,None]
        foreground=foreground|core
    return hard&~foreground


def protected_pixels(image,expected,hard,partial,material):
    """Reject occluding components connected to the surroundings of the paper."""
    h,s,v=cv.split(cv.cvtColor(image,cv.COLOR_BGR2HSV))
    th,ts,tv=cv.split(cv.cvtColor(expected,cv.COLOR_BGR2HSV))
    observed=image.astype(np.float32)
    reference=expected.astype(np.float32)
    a=cv.cvtColor(observed,cv.COLOR_BGR2GRAY)
    b=cv.cvtColor(reference,cv.COLOR_BGR2GRAY)
    diff=a-b
    # Ignore reasonable lighting changes and suppress mismatch caused by the
    # one-pixel antialiasing band around the expected black/white cells.
    near=cv.dilate(hard.astype(np.uint8),K5)>0
    same=(np.abs(diff)<23)&near
    bias=np.clip(np.median(diff[same]),-26,26) if same.any() else 0
    low=cv.erode(b,K3)+bias
    high=cv.dilate(b,K3)+bias
    outside=np.maximum(low-a,a-high)
    # Bluer tool parts cross the gray backing, often with a shade also used
    # on the blue base. Require a stronger local chromatic change there.
    hue_tool=(h>=84)&(h<=132)&(s>41)&(v>43)&(v<228)
    cold=hue_tool & ((ts<32)|(np.abs(s.astype(float)-ts)>39))
    if material=='blue':
        cold &= np.abs(v.astype(float)-tv)>30
    hue_gap=np.minimum(cv.absdiff(h,th),180-cv.absdiff(h,th))
    foreign=(s>52)&(ts<61)&(hue_gap>15)
    error=cv.morphologyEx(np.uint8((outside>(32 if partial else 52))|cold|foreign),
                          cv.MORPH_OPEN,K3)
    error=cv.morphologyEx(error,cv.MORPH_CLOSE,K3)
    count,labels,stats,_=cv.connectedComponentsWithStats(error)
    radius=7 if hard.sum()>3100 else 5
    collar=(cv.dilate(hard.astype(np.uint8),np.ones((radius,radius),np.uint8))>0)&~hard
    connected=np.bincount(labels[collar],minlength=count)
    ids=[c for c in range(1,count) if connected[c]>=6 and stats[c,cv.CC_STAT_AREA]>=28]
    foreground=np.isin(labels,ids) if ids else np.zeros(hard.shape,bool)
    foreground |= cv.morphologyEx(np.uint8(cold&near),cv.MORPH_OPEN,K5)>0
    # A fragment of paper often makes a tiny false occlusion island.
    if (foreground&hard).any():
        n,inner,regions,_=cv.connectedComponentsWithStats(np.uint8(foreground&hard))
        minimum=max(9,min(32,round(hard.sum()*.007)))
        small=np.flatnonzero(regions[1:,cv.CC_STAT_AREA]<minimum)+1
        foreground &= ~np.isin(inner,small)
    # Orange has its own coverage estimate in composite.
    _,cable,_=chroma_cable(image)
    foreground &= ~(cv.dilate(cable.astype(np.uint8),K5)>0)
    return foreground


def thumbnail(image):
    return cv.resize(image,(40,24),interpolation=cv.INTER_AREA).astype(np.float32)



class Sprite:
    def __init__(self,record,arrays):
        self.name=record['name']
        self.material=record.get('material','clear')
        self.start=np.float32(record['origin'])
        self.polys=[np.float32(p) for p in record['polygons']]
        self.raw=arrays[self.name+'.raw']
        self.fixed=arrays[self.name+'.fixed'] if self.name+'.fixed' in arrays else None
        self.tool=arrays[self.name+'.tool'] if self.name+'.tool' in arrays else None
        self.desc=arrays[self.name+'.desc']
        self.anchor=np.float32(record['anchor']) if 'anchor' in record else None
        self.mid=record.get('id')
        self.group=record.get('group')
        self.family=record.get('family')
        self.gray=cv.cvtColor(self.raw,cv.COLOR_BGR2GRAY)
        self.visible=rg.outline(self.gray.shape,self.polys)
        self.pose=None
        self.pose_index=-10
        self.gain=None
        self.gain_index=-10
        self.support=np.uint8((self.gray>7)|(self.visible>0))
        self.match_img=cv.resize(self.gray,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)

    def ncc(self,gray,H):
        return rg.normalized_match(self.gray,gray,H,self.support)

    def propose(self,gray,small,hits,index,previous=None):
        proposals=[]
        if self.anchor is not None:
            for hit in hits:
                if hit.mid!=self.mid:
                    continue
                h=cv.getPerspectiveTransform(self.anchor,hit.quad)
                pol=rg.project(h,np.concatenate(self.polys))
                if (not np.isfinite(pol).all() or
                    np.ptp(pol,axis=0).min()<12 or np.ptp(pol,axis=0).max()>max(gray.shape)*1.5):
                    continue
                rating=self.ncc(gray,h)
                if rating>.52:
                    proposals.append((rating+.025,h))
        if self.pose is not None:
            rating=self.ncc(gray,self.pose)
            if rating>.61:
                proposals.append((rating,self.pose))
            if previous is not None and index==self.pose_index+1 and rating<.88:
                moved=self.follow(previous,gray)
                if moved is not None:
                    alignment=self.ncc(gray,moved)
                    if alignment>.57:
                        proposals.append((alignment+.022,moved))
        if not proposals or max(r for r,_ in proposals)<.91:
            x,y=np.rint(self.start*.5).astype(int)
            w,h=self.match_img.shape[::-1]
            radius=26
            l,t=max(0,x-radius),max(0,y-radius)
            r,b=min(small.shape[1],x+w+radius),min(small.shape[0],y+h+radius)
            if r-l>=w and b-t>=h and w and h:
                match=cv.matchTemplate(small[t:b,l:r],self.match_img,cv.TM_CCOEFF_NORMED)
                np.nan_to_num(match,copy=False,nan=-1.,posinf=-1.,neginf=-1.)
                _,peak,_,(dx,dy)=cv.minMaxLoc(match)
                if peak>.53:
                    origin=np.float32([2*(l+dx),2*(t+dy)])
                    for shift in ((0,0),(-1,-1),(1,-1),(-1,1),(1,1)):
                        ox,oy=origin+shift
                        trial=np.float64([[1,0,ox],[0,1,oy],[0,0,1]])
                        score=self.ncc(gray,trial)
                        if score>.59:
                            proposals.append((score,trial))
        if not proposals:
            return None
        score,H=max(proposals,key=lambda p:p[0])
        if score<(.65 if self.fixed is not None else .72):
            return None
        self.pose,self.pose_index=H,index
        return score,H

    def feature_registration(self,gray,features,extractor,matcher,index):
        if not hasattr(self,'local_features'):
            self.local_features=extractor.detectAndCompute(self.gray,self.support)
        kp,desc=self.local_features
        now,now_desc=features
        if desc is None or now_desc is None or len(now_desc)<2:
            return None
        pairs=matcher.knnMatch(desc,now_desc,k=2)
        selected=[m for m,n in pairs if m.distance<.77*n.distance]
        if len(selected)<9:
            return None
        a=np.float32([kp[m.queryIdx].pt for m in selected])
        b=np.float32([now[m.trainIdx].pt for m in selected])
        H,mask=cv.findHomography(a,b,cv.RANSAC,2.7,maxIters=500)
        if H is None or mask.sum()<max(8,len(a)*.41):
            return None
        for poly in self.polys:
            q=rg.project(H,poly)
            area=abs(cv.contourArea(q))/max(1,abs(cv.contourArea(poly)))
            if not np.isfinite(q).all() or not .26<area<4 or not cv.isContourConvex(q):
                return None
        confidence=self.ncc(gray,H)
        if confidence<.77:
            return None
        self.pose,self.pose_index=H,index
        return confidence,H

    def follow(self,previous,gray):
        support=np.float32([[0,0],[self.gray.shape[1]-1,0],
                            [self.gray.shape[1]-1,self.gray.shape[0]-1],[0,self.gray.shape[0]-1]])
        points=rg.project(self.pose,support)
        l,t,r,b=rg.polygon_bounds(points,gray.shape,8)
        if min(r-l,b-t)<17:
            return None
        mask=rg.outline((b-t,r-l),[points-[l,t]])
        features=cv.goodFeaturesToTrack(previous[t:b,l:r],32,.018,5,mask=mask)
        if features is None or len(features)<6:
            return None
        features+=np.float32([l,t])
        found,status,_=cv.calcOpticalFlowPyrLK(previous,gray,features,None,
                                              winSize=(19,19),maxLevel=2)
        if found is None:
            return None
        inverse,back,_=cv.calcOpticalFlowPyrLK(gray,previous,found,None,
                                              winSize=(19,19),maxLevel=2)
        if inverse is None:
            return None
        valid=(status.ravel()>0)&(back.ravel()>0)&(np.linalg.norm(features-inverse,axis=(1,2))<1.35)
        if valid.sum()<6:
            return None
        transform,inliers=cv.estimateAffinePartial2D(features[valid],found[valid],
                                                     method=cv.RANSAC,ransacReprojThreshold=1.8)
        if transform is None or inliers.sum()<6 or not .79<np.linalg.norm(transform[:,0])<1.28:
            return None
        return np.vstack([transform,[0,0,1]]) @ self.pose

    def tile(self,frame,H):
        polys=[rg.project(H,p) for p in self.polys]
        l,t,r,b=rg.polygon_bounds(np.concatenate(polys),frame.shape,15)
        if min(r-l,b-t)<6:
            return None
        bias=np.float64([[1,0,-l],[0,1,-t],[0,0,1]])
        relative=bias@H
        size=(r-l,b-t)
        hard=rg.outline(size[::-1],[p-[l,t] for p in polys])>0
        if hard.sum()<18:
            return None
        hard=cv.dilate(hard.astype(np.uint8),K3)>0
        crop=frame[t:b,l:r]
        expected=cv.warpPerspective(self.raw,relative,size,borderMode=cv.BORDER_REPLICATE)
        known=None
        if self.fixed is not None:
            known=cv.warpPerspective(self.fixed,relative,size,borderMode=cv.BORDER_REPLICATE).astype(np.float32)
        tool=None
        if self.tool is not None:
            tool=cv.warpPerspective(self.tool,relative,size,flags=cv.INTER_NEAREST)>0
        return Tile((l,t,r,b),crop,hard,expected,self.material,known,tool,self)


@dataclass
class Tile:
    bounds:tuple
    crop:np.ndarray
    hard:np.ndarray
    expected:np.ndarray
    material:str
    fixed:np.ndarray|None=None
    tool:np.ndarray|None=None
    sprite:Sprite|None=None
    live:object=None
    partial:bool=True
    textured_anchor:bool=False
    source_code:float=0.
    balance_texture:bool=False



def green_collar(image,quad):
    footprint=rg.marker_polygon(quad,.25)
    l,t,r,b=rg.polygon_bounds(footprint,image.shape,8)
    if min(r-l,b-t)<16:
        return False
    local=quad-[l,t]
    body=rg.outline((b-t,r-l),[rg.marker_polygon(np.float32(local),.17)])>0
    pixels=material_pixels(image[t:b,l:r],'green')
    adjoining=(cv.dilate(body.astype(np.uint8),np.ones((13,13),np.uint8))>0)&~body
    return adjoining.sum()>=30 and (pixels&adjoining).sum()>.45*adjoining.sum()


class Atlas:
    def __init__(self,path,static=False):
        self.sprites=[]
        self.group_shift={}
        self.static=static
        self.reg=[]
        if path:
            with np.load(path,allow_pickle=False) as arrays:
                records=json.loads(str(arrays['metadata']))
                self.sprites=[Sprite(r,arrays) for r in records['sprites']]
                self.reg=[(bounds,arrays[f'region.{i}'])
                          for i,bounds in enumerate(records.get('register',[]))]
        self.descriptors=np.stack([s.desc for s in self.sprites]) if self.sprites else None
        self.previous=None
        self.texture_sprites=[s for s in self.sprites if s.material=='green'
                              and s.fixed is not None and s.anchor is not None]
        self.features=cv.SIFT_create(nfeatures=800,contrastThreshold=.012)
        self.matcher=cv.BFMatcher(cv.NORM_L2)

    def proposals(self,image,gray,hits,index,has_foreground=False):
        if not self.sprites:
            return []
        if self.static:
            return self.fixed_camera(gray,hits,has_foreground)
        thumb=thumbnail(gray)
        distance=np.minimum(np.abs(self.descriptors-thumb),70).mean((1,2))
        eligible=np.argsort(distance)[:8]
        small=cv.resize(gray,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
        matches=[]
        for sprite in self.texture_sprites:
            for hit in hits:
                edge=np.any((hit.quad<3)|(hit.quad>np.float32(gray.shape[::-1])-4))
                if hit.mid!=sprite.mid or (hit.age>14 and not edge):
                    continue
                if not green_collar(image,hit.quad):
                    continue
                matrix=cv.getPerspectiveTransform(sprite.anchor,hit.quad)
                score=sprite.ncc(gray,matrix)
                l,t,r,b=rg.polygon_bounds(hit.quad,gray.shape,12)
                q=hit.quad-np.float32([l,t])
                evidence=code_evidence(gray[t:b,l:r],q,hit.mid)[0] if min(r-l,b-t)>8 else 0.
                if score>.56 or (edge and evidence>.79):
                    matches.append(((1.65 if not hit.age else 1.12)+score,sprite,matrix))
        tracked=[i for i,s in enumerate(self.sprites) if index==s.pose_index+1]
        candidate_indices=dict.fromkeys([*eligible,*tracked])
        matched_families=set()
        scene_features=None
        for i in candidate_indices:
            if distance[i]>29 and i not in tracked:
                continue
            sprite=self.sprites[i]
            if sprite.family and sprite.family in matched_families:
                continue
            if any(sprite is template for _,template,_ in matches):
                continue
            proposed=sprite.propose(gray,small,hits,index,self.previous)
            if (not proposed and sprite.material=='green' and sprite.fixed is not None
                    and distance[i]<14 and index%4==0):
                if scene_features is None:
                    scene_features=self.features.detectAndCompute(gray,None)
                proposed=sprite.feature_registration(gray,scene_features,self.features,self.matcher,index)
            if proposed:
                score,H=proposed
                if sprite.family and score>.86:
                    matched_families.add(sprite.family)
                matches.append((score+(.12 if sprite.fixed is not None else 0),sprite,H))
        self.previous=gray
        return matches

    def fixed_camera(self,gray,hits,has_foreground=False):
        shifts=[]
        for (l,t,r,b),ref in self.reg:
            now=gray[t:b,l:r].astype(np.float32)
            if now.shape!=ref.shape:
                raise ValueError('Static atlas must match input dimensions')
            (dx,dy),confidence=cv.phaseCorrelate(ref,now)
            if confidence>.36 and max(abs(dx),abs(dy))<12:
                shifts.append([dx,dy])
        camera=np.median(shifts,axis=0) if shifts else np.zeros(2)
        groups={}
        direct={}
        for sprite in self.sprites:
            if sprite.anchor is None:
                continue
            anchor=np.float32(sprite.anchor+sprite.start+camera)
            matched=[h for h in hits if sprite.mid==h.mid and overlaps(h.quad,anchor)
                     and np.linalg.norm(anchor.mean(0)-h.quad.mean(0))<24]
            if not matched:
                # Camera jitter is small, but a tray may shift during contact.
                matched=[h for h in hits if sprite.mid==h.mid and
                         np.linalg.norm(anchor.mean(0)-h.quad.mean(0))<26 and not h.age]
            if matched:
                hit=min(matched,key=lambda h:np.linalg.norm(h.quad.mean(0)-anchor.mean(0)))
                direct[sprite.name]=hit
                if not hit.age:
                    groups.setdefault(sprite.group,[]).append(
                        np.median(hit.quad-(sprite.anchor+sprite.start),axis=0))
        for group,votes in groups.items():
            estimate=np.median(votes,axis=0)
            old=self.group_shift.get(group)
            self.group_shift[group]=(estimate if old is None or np.linalg.norm(old-estimate)>8
                                     else .68*estimate+.32*old)
        result=[]
        for sprite in self.sprites:
            shift=self.group_shift.get(sprite.group,camera)
            if sprite.name in direct:
                hit=direct[sprite.name]
                own=np.median(hit.quad-(sprite.anchor+sprite.start),axis=0)
                if np.linalg.norm(shift-own)<14:
                    shift=.53*shift+.47*own
            dx,dy=sprite.start+shift
            matrix=np.float64([[1,0,dx],[0,1,dy],[0,0,1]])
            score=sprite.ncc(gray,matrix)
            if (not has_foreground and score<.27 and sprite.name not in direct
                    and len(groups.get(sprite.group,()))<2):
                continue
            result.append((2.+score,sprite,matrix))
        return result


@dataclass
class PaintCache:
    mid:int
    quad:np.ndarray
    extent:np.ndarray
    material:str
    rgb:np.ndarray|None=None
    patch:np.ndarray|None=None
    last:int=0


def marker_tile(image,hit,cache,index,gray=None):
    q=hit.quad
    nearby=[p for p in cache if p.mid==hit.mid and index-p.last<14 and overlaps(q,p.quad)]
    state=min(nearby,key=lambda c:np.linalg.norm(q.mean(0)-c.quad.mean(0)),default=None)
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY) if gray is None else gray
    signature,colors=print_signature(image,gray,q,hit.mid)
    if hit.age and (signature<.66 or colors is None):
        return None
    if state is None or (not hit.age and index%4==0):
        margin=paper_extent(warp_marker(image,q))
    else:
        margin=state.extent
    if state is not None:
        margin=.26*margin+.74*state.extent
    qpaper=extent_polygon(q,margin)
    l,t,r,b=rg.polygon_bounds(qpaper,image.shape,18)
    if min(r-l,b-t)<9:
        return None
    tile_shape=(b-t,r-l)
    basis=q-np.float32([l,t])
    local=qpaper-np.float32([l,t])
    hard=rg.outline(tile_shape,[local])>0
    if not hard.any():
        return None
    hard=cv.dilate(hard.astype(np.uint8),K3)>0
    crop=image[t:b,l:r]
    material=rg.classify_surface(image,qpaper) if state is None else state.material
    # A nearby green lid can enter the donor collar of a different face.
    # Recheck green before inheriting a cached color model on sharp turns.
    if material=='green' and not green_collar(image,q):
        material='clear'
    if state is None:
        state=PaintCache(hit.mid,q,margin,material)
        cache.append(state)
    elif state.material!=material:
        state.material,state.patch=material,None
    state.quad,state.extent,state.last=q,margin,index
    if colors is not None:
        state.rgb=np.float32(colors) if state.rgb is None else .45*np.float32(colors)+.55*state.rgb
    expected=crop.copy()
    if state.rgb is not None:
        print_img=rg.DICTIONARY.generateImageMarker(hit.mid,SIDE)>0
        rect=np.tile(state.rgb[1],(UV_SIZE,UV_SIZE,1))
        rect[CENTER]=np.where(print_img[...,None],state.rgb[1],state.rgb[0])
        matrix=marker_matrix(basis)@FROM_UV
        expected_fill=cv.warpPerspective(rect,matrix,tile_shape[::-1],borderMode=cv.BORDER_REPLICATE)
        expected[hard]=np.clip(np.rint(expected_fill[hard]),0,255).astype(np.uint8)
    return Tile((l,t,r,b),crop,hard,expected,material,live=(state,basis),partial=bool(hit.age))


def grid_lines(image, patch, hard, donor):
    """Continue a visible grid line only when it meets both paper edges."""
    if hard.sum()<220 or max(hard.shape)>360:
        return patch
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(gray,31,85)
    edges[cv.dilate(hard.astype(np.uint8),K5)>0]=0
    lines=cv.HoughLinesP(edges,1,np.pi/180,12,minLineLength=9,maxLineGap=5)
    if lines is None:
        return patch
    lines=sorted(lines[:,0,:],key=lambda x:-np.hypot(x[2]-x[0],x[3]-x[1]))[:16]
    for x1,y1,x2,y2 in lines:
        dx,dy=x2-x1,y2-y1
        scale=np.hypot(dx,dy)
        if scale<10:
            continue
        vx,vy=dx/scale,dy/scale
        values=np.arange(-max(hard.shape),max(hard.shape)+1)
        x=np.rint(x1+values*vx).astype(int)
        y=np.rint(y1+values*vy).astype(int)
        valid=(x>=0)&(x<hard.shape[1])&(y>=0)&(y<hard.shape[0])
        x,y=x[valid],y[valid]
        inside=hard[y,x]
        inds=np.flatnonzero(inside)
        if len(inds)<10:
            continue
        left=np.arange(max(1,inds[0]-11),max(1,inds[0]-3))
        right=np.arange(inds[-1]+4,min(len(x)-1,inds[-1]+12))
        if min(len(left),len(right))<4:
            continue
        ox,oy=round(-vy*2),round(vx*2)
        def line_value(indices):
            xi,yi=x[indices],y[indices]
            if not donor[yi,xi].all():
                return 0
            p=gray[np.clip(yi+oy,0,gray.shape[0]-1),np.clip(xi+ox,0,gray.shape[1]-1)]
            n=gray[np.clip(yi-oy,0,gray.shape[0]-1),np.clip(xi-ox,0,gray.shape[1]-1)]
            return float(np.median(gray[yi,xi]-.5*p-.5*n))
        a,c=line_value(left),line_value(right)
        if min(a,c)<13:
            continue
        line=np.zeros(hard.shape,np.uint8)
        cv.line(line,(x[inds[0]],y[inds[0]]),(x[inds[-1]],y[inds[-1]]),255,1,cv.LINE_AA)
        boost=np.minimum(line.astype(np.float32)/255*.52*min(a,c),24)
        patch[hard]+=boost[hard,None]
    return patch


def estimate_fill(tile,exclude,foreground,index):
    crop=tile.crop
    hard=tile.hard
    material=tile.material
    distance=cv.distanceTransform(np.uint8(~hard),cv.DIST_L2,3)
    donors=(distance>=2)&(distance<=16)&~exclude&~foreground
    same=material_pixels(crop,material)
    if material=='clear':
        # A translucent flange can be heavily backlit. Keep the adjacent
        # bright flange as a donor even if the background beside it is dark.
        bright=same&(np.max(crop,axis=2)>172)
        nearest=donors&(distance<=9)
        if (bright&nearest).sum()>=max(22,.39*nearest.sum()):
            same=bright
    if (donors&same).sum()>22:
        donors &= same
    if tile.fixed is not None:
        if tile.balance_texture:
            target=donors & material_pixels(crop,'green') & (distance<=13)
            atlas_pixels=material_pixels(np.uint8(tile.fixed.clip(0,255)),'green')&hard
            if target.sum()>18 and atlas_pixels.sum()>30:
                gain=np.median(crop[target],axis=0)-np.median(tile.fixed[atlas_pixels],axis=0)
                gain=np.clip(gain,-42,104).astype(np.float32)
                sprite=tile.sprite
                if sprite.gain is not None and index-sprite.gain_index<=6:
                    gain=.26*gain+.74*sprite.gain
                sprite.gain,sprite.gain_index=gain,index
                return tile.fixed+gain
        delta=crop.astype(np.float32)-tile.expected.astype(np.float32)
        if tile.sprite.anchor is None and tile.sprite.group is not None:
            photometric=donors & (np.max(np.abs(delta),axis=2)<82)
            max_gain=64
        elif tile.textured_anchor:
            photometric=donors & material_pixels(tile.expected,material)
            photometric &= np.max(np.abs(delta),axis=2)<61
            max_gain=40
        else:
            photometric=donors&(np.max(np.abs(delta),axis=2)<34)
            max_gain=17
        if photometric.sum()>28:
            gain=np.clip(np.median(delta[photometric],axis=0),-max_gain,max_gain)
            sprite=tile.sprite
            if sprite.gain is not None and index-sprite.gain_index<8:
                gain=.23*gain+.77*sprite.gain
            sprite.gain,sprite.gain_index=gain,index
            tile.fixed+=gain
        elif tile.balance_texture and tile.sprite.gain is not None and index-tile.sprite.gain_index<=6:
            tile.fixed+=tile.sprite.gain
        return tile.fixed
    local=robust_plane(crop,donors)
    if local is None:
        if tile.live is None or tile.live[0].patch is None:
            return None
        state,q=tile.live
        return cv.warpPerspective(state.patch,marker_matrix(q)@FROM_UV,
                                  hard.shape[::-1],borderMode=cv.BORDER_REPLICATE)
    if tile.live is not None:
        state,q=tile.live
        projected=cv.warpPerspective(local,TO_UV@np.linalg.inv(marker_matrix(q)),
                                     (UV_SIZE,UV_SIZE),borderMode=cv.BORDER_REPLICATE)
        if state.patch is not None:
            local_previous=cv.warpPerspective(state.patch,marker_matrix(q)@FROM_UV,
                                               hard.shape[::-1],borderMode=cv.BORDER_REPLICATE)
            delta=np.median(local[hard]-local_previous[hard],axis=0)
            if np.linalg.norm(delta)<32:
                local=.32*local+.68*(local_previous+np.clip(delta,-6,6)*.55)
                projected=cv.warpPerspective(local,TO_UV@np.linalg.inv(marker_matrix(q)),
                                             (UV_SIZE,UV_SIZE),borderMode=cv.BORDER_REPLICATE)
        state.patch=projected
    if material=='clear':
        return grid_lines(crop,local,hard,~exclude&~foreground)
    return local



def paper_appearance(tile,occluder=None):
    """Compare the pixels on the paper itself, excluding the rest of the atlas."""
    paper=tile.hard if occluder is None else tile.hard&~occluder
    if paper.sum()<18:
        return 0.
    target=cv.cvtColor(tile.crop,cv.COLOR_BGR2GRAY)[paper].astype(np.float32)
    expected=cv.cvtColor(tile.expected,cv.COLOR_BGR2GRAY)[paper].astype(np.float32)
    target-=np.median(target)
    expected-=np.median(expected)
    target=np.clip(target,-72,72)
    expected=np.clip(expected,-72,72)
    if np.sqrt(np.mean(target**2))<14 or np.sqrt(np.mean(expected**2))<14:
        return 0.
    return float(np.dot(target,expected)/max(1.,np.linalg.norm(target)*np.linalg.norm(expected)))


def projected_code(tile,H,gray,occluder=None):
    sprite=tile.sprite
    if sprite.anchor is None:
        return 0.
    l,t,r,b=tile.bounds
    q=rg.project(H,sprite.anchor)-np.float32([l,t])
    return float(code_evidence(gray[t:b,l:r],q,sprite.mid,occluder)[0])


def atlas_paper_supported(tile,H,gray,static,occluder=None):
    """Require positive evidence of paper before giving a tile rendering priority."""
    code=projected_code(tile,H,gray,occluder)
    appearance=paper_appearance(tile,occluder)
    if static:
        if tile.sprite.anchor is None:
            # A blank paper has no code. Verify its pale interior directly.
            pixels=cv.cvtColor(tile.crop,cv.COLOR_BGR2GRAY)
            expected=cv.cvtColor(tile.expected,cv.COLOR_BGR2GRAY)
            visible=tile.hard if occluder is None else tile.hard&~occluder
            likely=(pixels>135)&(np.abs(pixels.astype(np.int16)-expected)<46)&visible
            return (likely.sum()>max(17,.28*visible.sum()) or appearance>.72,code)
        return (code>=.74 or appearance>.64,code)
    if tile.sprite.anchor is not None:
        return (code>=.79 or appearance>.72,code)
    return (appearance>.57,code)


class Painter:
    def __init__(self,atlas,tracks,qa=None):
        self.atlas=atlas
        self.tracks=tracks
        self.cache=[]
        self.previous=None
        self.qa=qa
        self.counts=Counter()
        self.review=[]
        self.detector=rg.make_detector()
        self.worst=[]

    def __call__(self,index,time,frame,foreground_mask=None):
        hits=self.tracks.pop()
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        self.cache=[p for p in self.cache if index-p.last<14]
        atlas=self.atlas.proposals(frame,gray,hits,index,foreground_mask is not None)
        tiles=[]
        for score,sprite,H in sorted(atlas,key=lambda a:-a[0]):
            tile=sprite.tile(frame,H)
            if tile is not None:
                l,t,r,b=tile.bounds
                occluder=None if foreground_mask is None else foreground_mask[t:b,l:r]
                supported,code=atlas_paper_supported(tile,H,gray,self.atlas.static,occluder)
                if not supported:
                    continue
                tile.textured_anchor=(sprite.material=='green' and sprite.anchor is not None
                                      and (code>=.80 or (not self.atlas.static and score>2.20)))
                tile.source_code=code
                if tile.textured_anchor and not self.atlas.static:
                    h,s,v=cv.split(cv.cvtColor(tile.crop,cv.COLOR_BGR2HSV))
                    fringe=cv.dilate(tile.hard.astype(np.uint8),K5)>0
                    tile.hard |= fringe & (s<68)&(v>143)
                    tile.balance_texture=True
                tiles.append(tile)
        coverage=np.zeros(gray.shape,bool)
        for tile in tiles:
            l,t,r,b=tile.bounds
            coverage[t:b,l:r] |= tile.hard
        for hit in hits:
            q=hit.quad
            l,t,r,b=rg.polygon_bounds(rg.marker_polygon(q,.12),gray.shape)
            if min(r-l,b-t)<5:
                continue
            footprint=rg.outline((b-t,r-l),[rg.marker_polygon(q,.12)-[l,t]])>0
            if footprint.any() and coverage[t:b,l:r][footprint].mean()>.86:
                continue
            tile=marker_tile(frame,hit,self.cache,index,gray)
            if tile is None:
                continue
            tiles.append(tile)
            l,t,r,b=tile.bounds
            coverage[t:b,l:r] |= tile.hard
        out=frame.copy()
        changed=np.zeros(gray.shape,bool)
        guarded=np.zeros(gray.shape,bool)
        contributions=Counter()
        for tile in tiles:
            l,t,r,b=tile.bounds
            roi=np.s_[t:b,l:r]
            hard=tile.hard&~changed[roi]&~guarded[roi]
            count=hard.sum()
            if count<5 or (tile.sprite is not None and count<.14*tile.hard.sum()):
                continue
            foreground=protected_pixels(tile.crop,tile.expected,tile.hard,tile.partial,tile.material)
            if tile.textured_anchor:
                h,s,v=cv.split(cv.cvtColor(tile.crop,cv.COLOR_BGR2HSV))
                # A fully decoded black-and-white print must not protect its
                # own pale backing under different exposure. Keep the cool
                # tool contour and the orange boundary from separate cues.
                foreground &= cv.dilate(np.uint8((h>=83)&(h<=133)&(s>61)&(v>48)),K3)>0
            if tile.tool is not None:
                same=np.abs(tile.crop.astype(np.int16)-tile.expected.astype(np.int16)).mean(2)<39
                tool=cv.morphologyEx(np.uint8(tile.tool&same),cv.MORPH_CLOSE,K5)>0
                foreground |= tool
            if foreground_mask is not None:
                independently_protected=foreground_mask[roi]
                assessed=(tile.sprite is not None and self.atlas.static
                          and (tile.source_code>=.77 or tile.sprite.anchor is None))
                if assessed:
                    # Positive code evidence establishes the paper; the
                    # independently tracked tool gives its visible boundary.
                    foreground=independently_protected.copy()
                else:
                    foreground |= independently_protected
            if (self.atlas.static and tile.sprite is not None and
                    tile.sprite.anchor is None):
                occluder=None if foreground_mask is None else foreground_mask[roi]
                if paper_appearance(tile,occluder)<.72:
                    current=cv.cvtColor(tile.crop,cv.COLOR_BGR2GRAY)
                    expected=cv.cvtColor(tile.expected,cv.COLOR_BGR2GRAY)
                    paper_like=(current>135)&(np.abs(current.astype(np.int16)-expected)<46)
                    foreground |= ~paper_like
            cover=coverage[roi]
            fill=estimate_fill(tile,cover,foreground,index)
            if fill is None:
                continue
            if tile.balance_texture:
                at_edge=cv.distanceTransform(np.uint8(tile.hard),cv.DIST_L2,3)
                green=material_pixels(tile.crop,'green')&(at_edge<3.2)&tile.hard
                weight=np.minimum(at_edge[green,None]/3.2,1)
                fill[green]=fill[green]*weight+tile.crop[green]*(1-weight)
            valid=composite(tile.crop,fill,hard,foreground)
            guarded[roi] |= hard & ~valid
            if not valid.any():
                continue
            out[roi][valid]=np.clip(np.rint(fill[valid]),0,255).astype(np.uint8)
            changed[roi] |= valid
            contributions['reference' if tile.sprite is not None else 'detected']+=1
        if not self.atlas.static and changed.any():
            rescued=self.clear_surviving_codes(frame,out,gray,hits,coverage,changed,index,foreground_mask)
            contributions['detected']+=rescued
            self.counts['surviving_codes_repaired']+=rescued
        self.counts['frames']+=1
        self.counts['edited_frames']+=int(changed.any())
        self.counts['frames_with_decoded_tags']+=int(any(not hit.age for hit in hits))
        self.counts['frames_with_verified_partial_tracks']+=int(any(hit.age for hit in hits))
        self.counts['partial_tracks_forward_or_backward']+=sum(bool(hit.age) for hit in hits)
        self.counts['frames_with_reference_patches']+=int(contributions['reference']>0)
        self.counts['frames_with_automatic_patches']+=int(contributions['detected']>0)
        self.counts['protected_pixels_in_paper_footprints']+=int(guarded.sum())
        if self.qa is not None:
            self.check(index,time,frame,out,gray,changed,guarded)
        return out

    def clear_surviving_codes(self,frame,out,gray,hits,coverage,changed,index,foreground_mask):
        # A verified code can survive if a less accurate overlapping atlas
        # candidate protected its geometry. Recheck the same observed pose
        # and use the detected print to recover the missed part.
        remaining=0
        for hit in hits:
            if hit.age:
                continue
            l,t,r,b=rg.polygon_bounds(rg.marker_polygon(hit.quad,.19),gray.shape,2)
            if min(r-l,b-t)<9 or not coverage[t:b,l:r].any():
                continue
            local=hit.quad-np.float32([l,t])
            output_gray=cv.cvtColor(out[t:b,l:r],cv.COLOR_BGR2GRAY)
            original=gray[t:b,l:r]
            if code_evidence(original,local,hit.mid)[0]<.88:
                continue
            if code_evidence(output_gray,local,hit.mid)[0]<.87:
                continue
            tile=marker_tile(frame,hit,self.cache,index,gray)
            if tile is None:
                continue
            l,t,r,b=tile.bounds
            roi=np.s_[t:b,l:r]
            fg=protected_pixels(tile.crop,tile.expected,tile.hard,False,tile.material)
            h,s,v=cv.split(cv.cvtColor(tile.crop,cv.COLOR_BGR2HSV))
            fg &= cv.dilate(np.uint8((h>=83)&(h<=133)&(s>42)&(v>42)),K3)>0
            if foreground_mask is not None:
                fg |= foreground_mask[roi]
            fill=estimate_fill(tile,coverage[roi],fg,index)
            if fill is None:
                continue
            active=composite(tile.crop,fill,tile.hard,fg)
            if active.any():
                out[roi][active]=np.clip(np.rint(fill[active]),0,255).astype(np.uint8)
                changed[roi] |= active
                remaining+=1
        return remaining

    def check(self,index,time,src,out,gray,changed,guarded):
        current=cv.cvtColor(out,cv.COLOR_BGR2GRAY)
        if self.previous is not None:
            old_gray,old_current,old_mask=self.previous
            stationary=(changed|old_mask)&(cv.absdiff(gray,old_gray)<4)
            amount=int(stationary.sum())
            jumps=int((stationary&(cv.absdiff(current,old_current)>12)).sum())
            self.counts['stable_source_pairs']+=amount
            self.counts['output_jumps_in_stable_pairs']+=jumps
            if jumps>max(45,amount*.035):
                self.worst.append((jumps/max(1,amount),index,round(time,5),jumps))
        self.previous=(gray,current,changed)
        if index%5==0:
            residual=[]
            tags=rg.find_tags(current,self.detector,self.qa,variants=False)
            for mid,q in tags:
                hit,n=rg.cell_agreement(current,q,mid)
                if hit and n>=26:
                    residual.append((mid,q.mean(0).round(1).tolist()))
            if residual:
                self.review.append((index,round(time,5),residual))


class ForegroundMasks:
    """Source-bound foreground masks indexed by decoded frame order."""

    def __init__(self,path,source):
        self.frames={}
        with np.load(path,allow_pickle=False) as archive:
            metadata=json.loads(str(archive['metadata']))
            if metadata['source_key']!=scan_key(source,None):
                raise ValueError('Foreground mask archive belongs to a different source')
            for clip in metadata['clips']:
                l,t,r,b=clip['bounds']
                masks=archive[clip['name']]
                if min(l,t)<0 or masks.shape[1:]!=(b-t,r-l):
                    raise ValueError('Invalid foreground mask bounds')
                for i,mask in enumerate(masks,clip['first_frame']):
                    if i in self.frames:
                        raise ValueError(f'Overlapping foreground masks at frame {i}')
                    self.frames[i]=(clip['bounds'],mask)

    def get(self,index,shape):
        selected=self.frames.get(index)
        if selected is None:
            return None
        (l,t,r,b),mask=selected
        if r>shape[1] or b>shape[0]:
            raise ValueError('Foreground mask extends outside the source frame')
        full=np.zeros(shape,bool)
        full[t:b,l:r]=mask>0
        return full


def process(source,target,ids,scan_path,atlas_path=None,static=False,foreground_path=None):
    record=json.loads(scan_path.read_text()) if scan_path.is_file() else {}
    observations=record.get('frames')
    if observations is None or record.get('key')!=scan_key(source,ids):
        observations=detect(source,ids,scan_path)
    painter=Painter(Atlas(atlas_path,static),BufferedTracks(source,observations,extended=not static),ids)
    foreground=ForegroundMasks(foreground_path,source) if foreground_path else None
    def paint(index,time,frame):
        mask=foreground.get(index,frame.shape[:2]) if foreground is not None else None
        return painter(index,time,frame,foreground_mask=mask)
    count=rg.render(source,target,paint)
    if count!=len(observations):
        raise ValueError('Detection cache frame count does not match the input')
    report=dict(painter.counts)
    report['source']=str(source)
    report['output']=str(target)
    report['atlas']=str(atlas_path) if atlas_path else None
    report['foreground_frames']=len(foreground.frames) if foreground else 0
    report['detection_sample_step']=5
    report['decoded_candidates']=painter.review
    report['temporal_review_candidates']=sorted(painter.worst,reverse=True)[:100]
    rg.save_json(target.with_suffix('.json'),report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    s=sub.add_parser('scan')
    s.add_argument('source',type=Path)
    s.add_argument('output',type=Path)
    s.add_argument('--ids',nargs='+',type=int)
    v=sub.add_parser('view')
    v.add_argument('source',type=Path)
    v.add_argument('output',type=Path)
    v.add_argument('--ids',nargs='+',type=int,default=list(range(50)))
    v.add_argument('--scan',type=Path)
    v.add_argument('--atlas',type=Path)
    v.add_argument('--static',action='store_true')
    v.add_argument('--foreground',type=Path,help='Source-bound foreground masks')
    g=sub.add_parser('group')
    g.add_argument('--ego',type=Path,required=True)
    g.add_argument('--left-wrist',type=Path,required=True)
    g.add_argument('--right-wrist',type=Path,required=True)
    g.add_argument('--output',type=Path,required=True)
    g.add_argument('--ids',nargs='+',type=int,default=list(range(50)))
    g.add_argument('--atlas-dir',type=Path)
    g.add_argument('--static-ego',action='store_true',help='Use fixed-camera registration for Ego')
    args=parser.parse_args()
    if args.action=='view' and args.static and args.atlas is None:
        parser.error('--static requires --atlas')
    if args.action=='group' and args.static_ego and args.atlas_dir is None:
        parser.error('--static-ego requires --atlas-dir')
    if args.action=='scan':
        detect(args.source,args.ids,args.output)
    elif args.action=='view':
        process(args.source,args.output,args.ids,
                args.scan or args.output.with_suffix('.scan.json'),args.atlas,args.static,args.foreground)
    else:
        for name in ('ego','left_wrist','right_wrist'):
            atlas=args.atlas_dir/f'{name}.npz' if args.atlas_dir else None
            process(getattr(args,name),args.output/f'{name}_repaired.mp4',args.ids,
                    args.output/f'{name}.scan.json',atlas,name=='ego' and args.static_ego)


if __name__=='__main__':
    main()
