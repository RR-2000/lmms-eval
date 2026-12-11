#!/usr/bin/env python3
"""Plot oriented COMFORT direction/object confusions by camera/reference yaw."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/home/ramanathan/data/COMFORT_Oriented_3D/scenes.jsonl')
INPUT = ROOT / 'outputs/comfort_oriented_3d_direction_object_8'
OUT = INPUT / 'analysis/orientation_confusions'
DIRECTIONS = ('left','right','front','behind')
LABELS = (*DIRECTIONS, 'unmapped / parse')

def cardinal(deg):
    # Yaw convention: cardinal bins retain the dataset's 0/90/180/270 values.
    return int(round(float(deg)/90.0)*90) % 360

scenes={}
for line in DATA.open():
    s=json.loads(line)
    cam=s['camera_world_position']; look=s['camera_look_at_world']
    # Camera heading is its horizontal bearing from scene center toward look-at.
    import math
    bearing=math.degrees(math.atan2(look[1]-cam[1], look[0]-cam[0])) % 360
    s['_camera_yaw']=cardinal(bearing)
    s['_reference_yaw']=cardinal(s['reference_yaw_degrees'])
    scenes[s['scene_id']]=s

def selected(r):
    letter=str(r.get('predicted_option_letter') or '').upper()
    opts=r.get('options') or []
    return opts[ord(letter)-65] if len(letter)==1 and 'A'<=letter<='D' and len(opts)>ord(letter)-65 else None

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models={}
    for p in sorted((INPUT / 'submissions').glob('comfort_oriented_3d_direction_object_qwen3_vl_experiments.json')):
        model=p.parents[1].name; payload=json.load(p.open()); records=payload.get('records',payload)
        models[model]=records
    for group in ('camera','reference'):
      for yaw in (0,90,180,270):
       for fmt in ('direction','object'):
        mats=[]
        for model,records in sorted(models.items()):
         c=np.zeros((4,5),int)
         for r in records:
          s=scenes.get(str(r.get('scene_id'))); f=r.get('answer_format',r.get('variant'))
          if not s or cardinal(s['_'+group+'_yaw'])!=yaw or f!=fmt: continue
          gold=r.get('relation'); pred=selected(r)
          if fmt=='object' and pred:
           pred=next((d for d,n in s.get('objects_at_reference_directions',{}).items() if n==pred),None)
          i=DIRECTIONS.index(gold) if gold in DIRECTIONS else None
          j=DIRECTIONS.index(pred) if pred in DIRECTIONS else 4
          if i is not None:c[i,j]+=1
         mats.append((model,c))
        rows=int(np.ceil(len(mats)/2)); fig,axes=plt.subplots(rows,2,figsize=(15,4.4*rows),squeeze=False,layout='constrained')
        im=None
        for ax,(model,c) in zip(axes.flat,mats):
         pct=np.divide(c,c.sum(1,keepdims=True),out=np.zeros_like(c,dtype=float),where=c.sum(1,keepdims=True)!=0)*100
         im=ax.imshow(pct,cmap='Blues',vmin=0,vmax=100,aspect='auto')
         for i,j in np.ndindex(c.shape): ax.text(j,i,f'{pct[i,j]:.1f}%\n({c[i,j]})',ha='center',va='center',fontsize=7,color='white' if pct[i,j]>55 else 'black')
         ax.set_title(model); ax.set_xticks(range(5),[x.title() for x in LABELS],rotation=24,ha='right');ax.set_yticks(range(4),[x.title() for x in DIRECTIONS]);ax.set_xlabel('Predicted reference-relative direction');ax.set_ylabel('Gold reference-relative direction')
        for ax in axes.flat[len(mats):]:ax.set_visible(False)
        fig.suptitle(f'Oriented COMFORT — {fmt} answers, {group} yaw {yaw}°');fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.72,label='Within-row percentage')
        fig.savefig(OUT/f'{group}_yaw_{yaw}_{fmt}.png',dpi=200,bbox_inches='tight');plt.close(fig)
    # summarize counts/marginal prediction bias for reproducible inspection
    print(f'Wrote matrices for {len(models)} models to {OUT}')
if __name__=='__main__': main()
