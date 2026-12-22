#!/usr/bin/env python3
"""Prospectively fixed verification of the finite-trajectory null limit.

Each large common observation block is represented exactly by its independent
Gaussian sum and Wishart centered scatter (Bartlett factorization). No large-w
approximation enters the finite-window covariance paths. Entering/leaving
observations are shared across window lengths and with the limiting walk.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,time,argparse
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
ROOT=Path(__file__).resolve().parents[1]

def ai_squared(A,B):
 L=np.linalg.cholesky(A);X=np.linalg.solve(L,B)
 G=np.swapaxes(np.linalg.solve(L,np.swapaxes(X,-1,-2)),-1,-2)
 G=(G+np.swapaxes(G,-1,-2))/2
 ev=np.linalg.eigvalsh(G)
 if np.any(ev<=0):raise FloatingPointError('Nonpositive whitened eigenvalue; no floor used')
 return np.sum(np.log(ev)**2,axis=-1)

def profiles(C,lags):
 ai=[];frob=[]
 for ell in lags:
  ai.append(np.mean(ai_squared(C[:-ell],C[ell:])))
  frob.append(np.mean(np.sum((C[ell:]-C[:-ell])**2,axis=(-2,-1))))
 return np.asarray(ai),np.asarray(frob)

def slope(values,lags):
 if np.any(values<=0) or not np.isfinite(values).all():raise FloatingPointError('Unresolved mathematical profile')
 x=np.log(lags);xc=x-x.mean();return float(xc@np.log(values)/(xc@xc))

def algebra_checks(cfg):
 count=0
 for w in range(2,41):
  for h in range(0,2*w+1):
   N=w+h;v=np.zeros(N,dtype=np.int64);v[:w]=1;u=np.zeros(N,dtype=np.int64);u[h:h+w]=1
   Bnum=w*np.diag(u-v)-np.outer(u,u)+np.outer(v,v)
   k=min(h,w)
   assert int(np.sum(Bnum*Bnum))==2*k*w*w-2*k*k
   count+=1
 rng=np.random.default_rng(cfg['seed']+901);p=3;N=5
 L=rng.normal(size=(N,p,p));Sigma=L@L.transpose(0,2,1)+.4*np.eye(p)
 B=rng.normal(size=(N,N));B=(B+B.T)/2
 signal=np.einsum('i,iab->ab',np.diag(B),Sigma)
 tr=np.trace(Sigma,axis1=-2,axis2=-1);K=tr[:,None]*tr[None,:]+np.einsum('iab,jba->ij',Sigma,Sigma)
 target=float(np.sum(signal**2)+np.sum(B*B*K))
 Gamma=block_diag(*Sigma);independent=0.
 for a in range(p):
  for b in range(p):
   E=np.zeros((p,p));E[a,b]+=.5;E[b,a]+=.5
   T=np.kron(B,E);TG=T@Gamma
   independent+=2*np.trace(TG@TG)+np.trace(TG)**2
 assert abs(target-independent)<1e-10*target
 # A modest fresh Gaussian check of the deterministic heterogeneous formula.
 vals=[];ch=np.linalg.cholesky(Sigma)
 for start in range(0,cfg['heterogeneous_mc_pairs'],1000):
  m=min(1000,cfg['heterogeneous_mc_pairs']-start)
  x=rng.normal(size=(m,N,p))
  x=np.einsum('nij,bnj->bni',ch,x)
  Q=np.einsum('bia,ij,bjc->bac',x,B,x)
  vals.extend(np.sum(Q*Q,axis=(1,2)))
 vals=np.asarray(vals);mcse=vals.std(ddof=1)/np.sqrt(len(vals))
 lags=np.asarray(cfg['lags']);c=np.log(lags);c=(c-c.mean())/np.sum((c-c.mean())**2)
 centered_ensemble_slope=1+c@np.log(1-lags/126**2)
 return {'centered_identity_integer_checks':count,'heterogeneous_trace_formula':target,
 'independent_Kronecker_quadratic_form_evaluation':float(independent),
 'heterogeneous_mc_pairs':len(vals),'heterogeneous_mc_mean':float(vals.mean()),'heterogeneous_mcse':float(mcse),
 'heterogeneous_mc_z':float((vals.mean()-target)/mcse),'centered_Frobenius_ensemble_slope_w126':float(centered_ensemble_slope)}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--force',action='store_true');args=p.parse_args()
 cfgpath=ROOT/'config/new_noise_limit.json';cfg=json.loads(cfgpath.read_text());lock=json.loads((ROOT/'config/new_noise_limit_lock.json').read_text())
 digest=hashlib.sha256(cfgpath.read_bytes()).hexdigest()
 if digest!=lock['sha256']:raise RuntimeError('Changed prospectively locked validation configuration')
 if (ROOT/'results/new_limit_summary.csv').exists() and not args.force:print('Complete limit validation already exists; use --force to rerun');return
 start=time.perf_counter();audit=algebra_checks(cfg)
 n=cfg['dimension'];M=cfg['trajectory_matrices'];lags=np.asarray(cfg['lags']);N=cfg['replications'];windows=cfg['windows'];q=M-1
 rows=[];minus_all=np.empty((N,q,n));plus_all=np.empty_like(minus_all)
 common_sum=np.empty((N,len(windows),n));common_raw=np.empty((N,len(windows),n,n))
 for rep in range(N):
  rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],1,rep]))
  minus=rng.normal(size=(q,n));plus=rng.normal(size=(q,n));minus_all[rep]=minus;plus_all[rep]=plus
  minusouter=minus[:,:,None]*minus[:,None,:];plusouter=plus[:,:,None]*plus[:,None,:]
  dQ=np.concatenate([np.zeros((1,n,n)),np.cumsum(plusouter-minusouter,axis=0)])
  ds=np.concatenate([np.zeros((1,n)),np.cumsum(plus-minus,axis=0)])
  V=np.asarray([np.mean(np.sum((dQ[ell:]-dQ[:-ell])**2,axis=(1,2))) for ell in lags]);alpha_limit=slope(V,lags)
  row={'case':'limit','window':np.nan,'replicate':rep,'alpha':alpha_limit,'alpha_limit':alpha_limit,'alpha_difference':0.}
  for j,ell in enumerate(lags):row.update({f'scaled_ai_msd{ell}':V[j],f'raw_ai_msd{ell}':np.nan,f'scaled_frob_msd{ell}':V[j]})
  rows.append(row)
  for wi,w in enumerate(windows):
   m=w-q;nu=m-1
   if nu<n:raise ValueError('This exact Bartlett implementation needs common-block degrees of freedom >=dimension')
   r=np.random.default_rng(np.random.SeedSequence([cfg['seed'],2,rep,w]))
   z=r.normal(size=n);T=np.zeros((n,n));ind=np.tril_indices(n,-1);T[ind]=r.normal(size=len(ind[0]));T[np.arange(n),np.arange(n)]=np.sqrt(r.chisquare(nu-np.arange(n)))
   S=np.sqrt(m)*z;Q=T@T.T+np.outer(z,z);common_sum[rep,wi]=S;common_raw[rep,wi]=Q
   sums=S+minus.sum(axis=0)+ds
   raw=Q+minusouter.sum(axis=0)+dQ
   C=raw/w-sums[:,:,None]*sums[:,None,:]/w**2;C=(C+C.transpose(0,2,1))/2
   if np.linalg.eigvalsh(C).min()<=0:raise FloatingPointError('Finite-window sample covariance not SPD')
   A,F=profiles(C,lags);alpha=slope(A,lags)
   row={'case':f'w{w}','window':w,'replicate':rep,'alpha':alpha,'alpha_limit':alpha_limit,'alpha_difference':alpha-alpha_limit}
   for j,ell in enumerate(lags):row.update({f'scaled_ai_msd{ell}':w*w*A[j],f'raw_ai_msd{ell}':A[j],f'scaled_frob_msd{ell}':w*w*F[j]})
   rows.append(row)
  if (rep+1)%250==0:print(f'Paired limit validation: {rep+1}/{N}',flush=True)
 frame=pd.DataFrame(rows);frame.to_csv(ROOT/'results/new_limit_paths.csv',index=False)
 summaries=[]
 for case,g in frame.groupby('case',sort=False):
  d={'case':case,'window':g.window.iloc[0],'replications':len(g),'mean_alpha':g.alpha.mean(),'sd_alpha':g.alpha.std(ddof=1),
     'q025_alpha':g.alpha.quantile(.025),'q975_alpha':g.alpha.quantile(.975),'paired_alpha_rmse_to_limit':np.sqrt(np.mean(g.alpha_difference**2)),
     'paired_alpha_mean_difference':g.alpha_difference.mean()}
  for ell in lags:
   for prefix in ['scaled_ai','raw_ai','scaled_frob']:
    col=f'{prefix}_msd{ell}';d['mean_'+col]=g[col].mean();d['sd_'+col]=g[col].std(ddof=1)
   d[f'limit_expected_msd{ell}']=2*ell*n*(n+1)
  summaries.append(d)
 pd.DataFrame(summaries).to_csv(ROOT/'results/new_limit_summary.csv',index=False)
 np.savez_compressed(ROOT/'results/new_limit_inputs.npz',minus=minus_all,plus=plus_all,windows=np.asarray(windows),common_sum=common_sum,common_raw_second=common_raw)
 audit.update({'status':'completed','configuration_sha256':digest,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'elapsed_seconds':time.perf_counter()-start,'complete_independent_replications':N,'finite_window_paths':N*len(windows),'coupling':'Entering/leaving samples shared across all windows and limit; common blocks independent between window lengths.',
 'exact_distribution':'Common block of m=w−M+1 iid N(0,I) observations: sum=sqrt(m)z; centered scatter=T T^T independently, T_ii^2~chi2(m−1−i), T_ij~N(0,1) fori>j; raw second moment=scatter+zz^T.',
 'data_file':'results/new_limit_inputs.npz','parameter_selection':'None; fixed configuration locked before first numerical run.',
 'reserved_empirical_observations_used':0,'completed_utc':datetime.now(timezone.utc).isoformat()})
 (ROOT/'results/new_limit_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(pd.DataFrame(summaries)[['case','mean_alpha','sd_alpha','paired_alpha_rmse_to_limit','mean_raw_ai_msd5','mean_scaled_ai_msd5']].to_string(index=False),flush=True)
 print(json.dumps(audit,indent=2),flush=True)
if __name__=='__main__':main()
