"""Source-only null drift thresholds for bounded-latency partial windows."""
import hashlib
import json
import joblib
import numpy as np
import torch
from features import HERE,PROJECT,window_features
from model import BenignIDS,transform


def distance(mu,reference,center,scale):
    values=np.sort((mu-center)/scale,axis=0);n=len(values);m=len(reference)
    edges=np.unique(np.r_[np.arange(n+1)/n,np.arange(m+1)/m]);mid=(edges[:-1]+edges[1:])*.5
    a=np.minimum((mid*n).astype(int),n-1);b=np.minimum((mid*m).astype(int),m-1)
    return float((np.abs(values[a]-reference[b])*np.diff(edges)[:,None]).sum(0).mean())


def main():
    torch.set_num_threads(1);model=BenignIDS(HERE/'runtime_bundle.joblib');r=model.bundle['runtime'];path=PROJECT/'V7_early_exit/joint_edge_mqtt/data/edge/normal_15_calibration.npz'
    with np.load(path) as z:data={k:z[k].copy() for k in ['raw','flow','direction']}
    result={}
    for size in [128,256,512,1000]:
        values=[];starts=np.linspace(0,len(data['raw'])-size,min(80,len(data['raw'])//size),dtype=int)
        for start in starts:
            if (PROJECT/'.project_checks/FREEZE_REQUESTED.json').exists():raise SystemExit('Quota freeze')
            sl=slice(start,start+size);raw=window_features(data['raw'][sl],data['flow'][sl],data['direction'][sl]);x=transform(raw,model.bundle['normalizer'])
            with torch.inference_mode():mu=model.vae.mu(model.vae.encoder(torch.from_numpy(x))).numpy()
            values.append(distance(mu,r['reference'],r['center'],r['scale']))
        result[str(size)]=dict(threshold=float(np.quantile(values,.99,method='higher')),windows=len(values),scores=values)
        print('SOURCE_WINDOW',size,result[str(size)]['threshold'],flush=True)
    # Preserve the established full-window threshold; partial thresholds are a
    # conservative source-calibrated addition, not a target score adjustment.
    result['1000']['threshold']=r['drift_threshold']
    report=dict(source='Edge benign calibration only',target_opened=False,input=str(path.relative_to(PROJECT)),
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profiles=result,
        note='Nearest smaller size profile; not a finite-sample FAR guarantee. Full1000 threshold preserved.')
    (HERE/'window_profiles.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
