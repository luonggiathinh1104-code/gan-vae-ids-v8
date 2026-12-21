"""Random population observation before routing; never asserts true labels."""
import numpy as np,torch,json
from features import HERE
from model import transform
from calibrate_windows import distance

class PopulationObserver:
 def __init__(self,seed):
  self.seed=seed;self.windows=0;self.alert_run=0
  self.profiles=json.loads((HERE/'window_profiles.json').read_text())['profiles']
  self.population_profile=json.loads((HERE/'population_profile.json').read_text())
 def observe(self,source,raw):
  self.windows+=1;n=len(raw);rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.windows,901]))
  ix=np.sort(rng.choice(n,min(n,128),False));x=transform(np.asarray(raw,np.float32)[ix],source.bundle['normalizer'])
  with torch.inference_mode():mu=source.vae.mu(source.vae.encoder(torch.from_numpy(x))).numpy()
  reference=source.bundle['runtime'];score=distance(mu,reference['reference'],reference['center'],reference['scale'])
  sizes=[int(k) for k in self.population_profile['profiles'] if int(k)<=n]
  selected=str(max(sizes)) if sizes else None
  cut=self.population_profile['profiles'][selected]['threshold'] if selected else None;alert=cut is not None and score>cut
  if cut is not None:self.alert_run=self.alert_run+1 if alert else 0
  return dict(observer_windows=1,population_drift_score=score,population_drift_cut=cut,population_drift_alert=alert,population_drift_streak=self.alert_run,population_drift_rows=len(ix),population_observer_scope='Uniform sample before early routing; source size calibration is approximate for this sampling design',population_observer_labels=False)
