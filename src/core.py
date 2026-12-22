"""Shared, vectorized covariance estimation and finite-lag matrix diagnostics.

No experiment settings are selected here. The estimator matches sklearn's
centered Ledoit-Wolf ML covariance. Distances are ambient SPD distances, also
when evaluated on unit-diagonal correlation matrices. No eigenvalue clipping
or implicit diagonal jitter is applied: numerical failures remain observable.
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def estimate_correlations(returns, w=126, estimator='lw', shrinkage=0.1, batch_size=256):
    """Return (correlations, covariances, shrinkage) at each complete window.

    estimator: 'lw', 'sample' (centered ML), or 'fixed'. A numerical float is
    accepted as a fixed shrinkage coefficient. Sample covariance is allowed
    to be singular so callers can explicitly record its domain failures.
    """
    r=np.asarray(returns,dtype=float)
    if r.ndim!=2 or len(r)<w or not np.isfinite(r).all():
        raise ValueError('Finite T by n observations, T>=w, required')
    n=r.shape[1]; views=sliding_window_view(r,w,axis=0).transpose(0,2,1)
    K=len(views); cov=np.empty((K,n,n)); lam=np.empty(K)
    for first in range(0,K,batch_size):
        x=views[first:first+batch_size].copy(); x-=x.mean(axis=1,keepdims=True)
        S=np.matmul(x.transpose(0,2,1),x)/w
        mu=np.trace(S,axis1=-2,axis2=-1)/n
        frob2=np.sum(S*S,axis=(1,2))
        delta=np.maximum(frob2-n*mu*mu,0.0)
        if estimator=='lw':
            norm2=np.sum(x*x,axis=2)
            beta=np.maximum((np.mean(norm2*norm2,axis=1)-frob2)/w,0.)
            sh=np.divide(np.minimum(beta,delta),delta,out=np.zeros_like(delta),where=delta>0)
        elif estimator=='sample': sh=np.zeros(len(S))
        elif estimator=='fixed' or isinstance(estimator,(float,int)):
            value=shrinkage if estimator=='fixed' else float(estimator)
            if not 0<=value<=1:raise ValueError('Shrinkage must lie in [0,1]')
            sh=np.full(len(S),value)
        else: raise ValueError(f'Unknown estimator {estimator}')
        S*=1-sh[:,None,None]
        idx=np.arange(n);S[:,idx,idx]+=sh[:,None]*mu[:,None]
        cov[first:first+len(S)]=(S+S.transpose(0,2,1))/2
        lam[first:first+len(S)]=sh
    sd=np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1))
    if np.any(sd<=0):raise FloatingPointError('Nonpositive sample variance')
    cor=cov/sd[:,:,None]/sd[:,None,:]
    cor=(cor+cor.transpose(0,2,1))/2
    cor[:,np.arange(n),np.arange(n)]=1.
    return cor,cov,lam


def matrix_logs(a):
    a=np.asarray(a,dtype=float)
    ev,U=np.linalg.eigh((a+np.swapaxes(a,-1,-2))/2)
    if np.any(ev<=0) or not np.isfinite(ev).all():
        raise np.linalg.LinAlgError('Matrix logarithm requires positive eigenvalues')
    return (U*np.log(ev)[...,None,:])@np.swapaxes(U,-1,-2)


def squared_distances(A,B,metric='ai'):
    """Squared distance for a pair or a broadcast-compatible batch of SPD pairs."""
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    if metric=='frob': return np.sum((B-A)**2,axis=(-2,-1))
    if metric=='le': return np.sum((matrix_logs(B)-matrix_logs(A))**2,axis=(-2,-1))
    if metric!='ai':raise ValueError(metric)
    L=np.linalg.cholesky(A)
    X=np.linalg.solve(L,B)
    C=np.swapaxes(np.linalg.solve(L,np.swapaxes(X,-1,-2)),-1,-2)
    C=(C+np.swapaxes(C,-1,-2))/2
    ev=np.linalg.eigvalsh(C)
    if np.any(ev<=0) or not np.isfinite(ev).all():
        raise np.linalg.LinAlgError('Nonpositive whitened eigenvalue; no clipping applied')
    return np.sum(np.log(ev)**2,axis=-1)


def geometry(corr,M=60,lags=(1,2,5,10,20),metrics=('ai','le','frob'),unresolved_threshold=1e-24):
    """Profiles and slopes on every complete trailing M-matrix block.

    matrix_endpoint gives indices into the input matrix path. Values named
    amplitude5 are raw TAMSD(5)/n; displacement20 is d(R_t,R_t-20)/sqrt(n).
    Profiles are raw squared distances. NaN slope denotes an unresolved or
    undefined fit, never a covert log-epsilon substitution.
    """
    C=np.asarray(corr,dtype=float);K,n,_=C.shape
    lags=np.asarray(lags,dtype=int)
    if M<2 or K<M or np.any(lags<=0) or np.any(lags>=M):
        raise ValueError('Need K>=M>=2 and 0<lags<M')
    endpoints=np.arange(M-1,K);ans={'matrix_endpoint':endpoints}
    x=np.log(lags.astype(float));xc=x-x.mean();xx=xc@xc
    logs=matrix_logs(C) if 'le' in metrics else None
    for metric in metrics:
        cache={}
        for lag in sorted(set(lags.tolist()+[5,20])):
            if lag>=K:continue
            if metric=='le':d2=np.sum((logs[lag:]-logs[:-lag])**2,axis=(1,2))
            else:d2=squared_distances(C[:-lag],C[lag:],metric)
            cache[lag]=d2
        profile=np.empty((len(endpoints),len(lags)))
        for j,lag in enumerate(lags):
            cs=np.r_[0.,np.cumsum(cache[int(lag)])]
            profile[:,j]=(cs[endpoints-lag+1]-cs[endpoints-M+1])/(M-lag)
        # Roundoff in a cumulative sum can cause a tiny negative difference.
        # Mark it unresolved instead of altering the underlying distances.
        good=np.isfinite(profile).all(axis=1)&(profile>unresolved_threshold).all(axis=1)
        alpha=np.full(len(endpoints),np.nan);r2=np.full(len(endpoints),np.nan)
        if xx>0 and good.any():
            y=np.log(profile[good]);yc=y-y.mean(axis=1,keepdims=True)
            slope=yc@xc/xx;total=np.sum(yc*yc,axis=1)
            residual=np.sum((yc-slope[:,None]*xc)**2,axis=1)
            alpha[good]=slope
            r2[good]=np.divide(total-residual,total,out=np.full_like(total,np.nan),where=total>0)
        disp=np.full(len(endpoints),np.nan)
        valid=endpoints>=20
        if 20 in cache:disp[valid]=np.sqrt(np.maximum(cache[20][endpoints[valid]-20],0.)/n)
        amp=np.full(len(endpoints),np.nan)
        if 5 in lags:amp=profile[:,int(np.flatnonzero(lags==5)[0])]/n
        ans.update({f'{metric}_profile':profile,f'{metric}_alpha':alpha,
                    f'{metric}_r2':r2,f'{metric}_displacement20':disp,
                    f'{metric}_amplitude5':amp})
    return ans


def qlike(y,q):
    ratio=np.asarray(y,dtype=float)/np.asarray(q,dtype=float)
    if np.any(ratio<=0) or not np.isfinite(ratio).all():
        raise FloatingPointError('Positive finite risks required')
    return ratio-np.log(ratio)-1


def wilson_interval(k,n,z=1.959963984540054):
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
