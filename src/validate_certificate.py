#!/usr/bin/env python3
"""Controlled algebraic validation of the root-MSD resolution certificate.

This uses bounded deterministic-size matrix perturbations. Coverage here is
not a financial/statistical confidence claim: epsilon is a supplied valid bound.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from core import geometry,squared_distances
ROOT=Path(__file__).resolve().parents[1]

def certificate(observed,epsilon,lags,M):
 a=float(np.linalg.eigvalsh(observed).min())
 g=geometry(observed,M,lags,metrics=('ai',))
 p=g['ai_profile'][0];roots=np.sqrt(p);alpha=float(g['ai_alpha'][0])
 out={'observed_alpha':alpha,'observed_eigenfloor':a,'epsilon':epsilon,'certified':False,'lower':np.nan,'upper':np.nan,'width':np.nan}
 if epsilon>=a:return out
 point=-np.log1p(-epsilon/a);e=2*point
 out.update(point_error_bound=point,pair_error_bound=e,largest_relative_profile_uncertainty=float(e/roots.min()))
 if np.any(roots<=e):return out
 x=np.log(lags);c=(x-x.mean())/np.sum((x-x.mean())**2)
 L=2*np.log(roots-e);U=2*np.log(roots+e)
 lower=float(np.sum(np.where(c>=0,c*L,c*U)));upper=float(np.sum(np.where(c>=0,c*U,c*L)))
 out.update(certified=True,lower=lower,upper=upper,width=upper-lower)
 return out

def main():
 p=ROOT/'config/certificate.json';cfg=json.loads(p.read_text());lock=json.loads((ROOT/'config/certificate_lock.json').read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==lock['sha256']
 n=cfg['dimension'];M=cfg['matrices'];lags=np.asarray(cfg['lags']);h=np.linspace(-1,1,n);h/=np.linalg.norm(h)
 t=np.linspace(0,1,M);latent=np.array([np.diag(np.exp(v*h)) for v in t]);truth=geometry(latent,M,lags,metrics=('ai',))['ai_alpha'][0]
 assert abs(truth-2)<1e-12
 rows=[]
 for level,epsilon in enumerate(cfg['epsilon_grid']):
  for rep in range(cfg['replications']):
   rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],level,rep]))
   z=rng.standard_normal((M,n,n));z=(z+z.transpose(0,2,1))/2;z/=np.linalg.norm(z,axis=(1,2))[:,None,None]
   observed=latent+epsilon*z
   row=certificate(observed,epsilon,lags,M);row.update(replicate=rep,true_alpha=float(truth))
   truepoint=float(np.sqrt(squared_distances(latent,observed,'ai')).max())
   assert truepoint<=row['point_error_bound']+5e-14
   row['actual_max_point_error']=truepoint
   row['covered']=bool(row['certified'] and row['lower']<=truth<=row['upper'])
   if row['certified']:assert row['covered']
   rows.append(row)
 a=pd.DataFrame(rows);a.to_csv(ROOT/'results/certificate_paths.csv',index=False)
 summary=[]
 for epsilon,g in a.groupby('epsilon',sort=True):
  good=g[g.certified];summary.append({'epsilon':epsilon,'n':len(g),'certified_fraction':g.certified.mean(),'coverage_among_certified':good.covered.mean() if len(good) else np.nan,'mean_alpha':g.observed_alpha.mean(),'sd_alpha':g.observed_alpha.std(),'mean_certificate_width':good.width.mean() if len(good) else np.nan,'mean_relative_uncertainty':g.largest_relative_profile_uncertainty.mean()})
 b=pd.DataFrame(summary);b.to_csv(ROOT/'results/certificate_summary.csv',index=False)
 (ROOT/'validation/certificate_audit.json').write_text(json.dumps({'status':'passed','paths':len(a),'true_alpha':float(truth),'certified':int(a.certified.sum()),'misses_among_certified':int((a.certified&~a.covered).sum()),'configuration_sha256':lock['sha256'],'scope':'Controlled bounded perturbations; this is algebraic enclosure validation, not estimated market confidence coverage.'},indent=2)+'\n')
 print(b.to_string(index=False))
if __name__=='__main__':main()
