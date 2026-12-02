"""Create a time-independent visual atlas from a JSON manifest and still images."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import auto_repair as repair
import repair_group as geometry


def load_image(base,name,grayscale=False):
    image=cv.imread(str(base/name),cv.IMREAD_GRAYSCALE if grayscale else cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot open {base/name}')
    return image


def pack(manifest,output):
    spec=json.loads(manifest.read_text())
    base=manifest.parent
    arrays={}
    metadata={'sprites':[],'register':spec.get('register',[])}
    for index,item in enumerate(spec['items']):
        key=f'tile-{index:03d}'
        raw=load_image(base,item['image'])
        polys=[np.float32(p) for p in item['polygons']]
        if not polys or any(p.ndim!=2 or len(p)<3 or p.shape[1]!=2 or not np.isfinite(p).all() for p in polys):
            raise ValueError(f'{item["image"]}: provide valid paper polygons')
        l,t,r,b=geometry.polygon_bounds(np.concatenate(polys),raw.shape,35)
        if min(r-l,b-t)<12:
            raise ValueError(f'{item["image"]}: paper footprint is outside the image')
        crop=np.s_[t:b,l:r]
        position=np.float32([l,t])
        record={'name':key,'material':item.get('material','clear'),
                'origin':[l,t],'polygons':[(p-position).tolist() for p in polys]}
        for field in ('group','family'):
            if field in item:
                record[field]=item[field]
        if 'anchor' in item:
            anchor=np.float32(item['anchor'])
            if anchor.shape!=(4,2) or not np.isfinite(anchor).all() or not 0<=item['id']<50:
                raise ValueError('Provide four ordered marker corners and an ID from 0 to 49')
            record.update({'anchor':(anchor-position).tolist(),'id':item['id']})
        arrays[key+'.raw']=raw[crop]
        arrays[key+'.desc']=repair.thumbnail(cv.cvtColor(raw,cv.COLOR_BGR2GRAY))
        for field,suffix in (('clean','fixed'),('foreground','tool')):
            if field in item:
                layer=load_image(base,item[field],grayscale=(field=='foreground'))
                if layer.shape[:2]!=raw.shape[:2]:
                    raise ValueError(f'{item[field]} does not match {item["image"]}')
                arrays[f'{key}.{suffix}']=layer[crop]
        metadata['sprites'].append(record)
    if metadata['register']:
        src=load_image(base,spec['register_image'],grayscale=True)
        for i,(l,t,r,b) in enumerate(metadata['register']):
            if not (0<=l<r<=src.shape[1] and 0<=t<b<=src.shape[0] and min(r-l,b-t)>6):
                raise ValueError('Registration regions must be inside the image')
            arrays[f'region.{i}']=src[t:b,l:r].astype(np.float32)
    output.parent.mkdir(parents=True,exist_ok=True)
    arrays['metadata']=np.array(json.dumps(metadata))
    with output.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    print(f'{output}: {len(metadata["sprites"])} visual references')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    pack(args.manifest,args.output)


if __name__=='__main__':
    main()
