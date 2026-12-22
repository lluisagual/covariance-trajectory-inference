#!/usr/bin/env python3
"""Fixed-design joint-window inference and local-power experiments.

The design is read from config/inference_v2.json. Gaussian common blocks use
exact sufficient statistics, not an asymptotic approximation. Elliptical
Student-t5 common blocks are simulated in chunks. No clipping/jitter is used.
The same boundary/core Gaussian draws are shared across local amplitudes.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm, chi2, ncx2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inference_v2 import infer_ai, lag_constants, profile_slope

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/v2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gaussian_common(rng, batch, count, n):
    if count - 1 < n:
        raise ValueError("Exact common-block Bartlett factor needs count-1>=n")
    z = rng.normal(size=(batch, n))
    T = np.zeros((batch, n, n))
    ii, jj = np.tril_indices(n, -1)
    T[:, ii, jj] = rng.normal(size=(batch, len(ii)))
    T[:, np.arange(n), np.arange(n)] = np.sqrt(
        rng.chisquare(count - 1 - np.arange(n), size=(batch, n))
    )
    return np.sqrt(count) * z, T @ T.transpose(0, 2, 1) + z[:, :, None] * z[:, None, :]


def draw_t5(rng, batch, count, n):
    # One radial chi-square per vector gives an elliptical multivariate t law.
    # Scaling by sqrt((nu-2)/chi-square_nu) makes its covariance exactly I.
    z = rng.normal(size=(batch, count, n))
    z *= np.sqrt(3 / rng.chisquare(5, size=(batch, count, 1)))
    return z


def student_common(rng, batch, count, n, chunk=2048):
    total = np.zeros((batch, n))
    raw = np.zeros((batch, n, n))
    for start in range(0, count, chunk):
        x = draw_t5(rng, batch, min(chunk, count-start), n)
        total += x.sum(axis=1)
        raw += x.transpose(0, 2, 1) @ x
    return total, raw


def covariance_path(minus, plus, core_sum, core_raw, w):
    batch, m, n = minus.shape
    minus_outer = minus[..., :, None] * minus[..., None, :]
    plus_outer = plus[..., :, None] * plus[..., None, :]
    dsum = np.concatenate([np.zeros((batch, 1, n)),
                           np.cumsum(plus-minus, axis=1)], axis=1)
    draw = np.concatenate([np.zeros((batch, 1, n, n)),
                           np.cumsum(plus_outer-minus_outer, axis=1)], axis=1)
    sums = (core_sum + minus.sum(axis=1))[:, None, :] + dsum
    raw = (core_raw + minus_outer.sum(axis=1))[:, None, :, :] + draw
    C = raw / w - sums[..., :, None]*sums[..., None, :] / w**2
    C = (C + C.swapaxes(-1, -2))/2
    return C, draw / 2


def endpoint_covariances(minus, plus, core_sum, core_raw, w):
    s0 = core_sum + minus.sum(axis=1)
    s1 = core_sum + plus.sum(axis=1)
    q0 = core_raw + minus.transpose(0, 2, 1) @ minus
    q1 = core_raw + plus.transpose(0, 2, 1) @ plus
    c0 = q0/w - s0[:, :, None]*s0[:, None, :]/w**2
    c1 = q1/w - s1[:, :, None]*s1[:, None, :]/w**2
    return (c0+c0.transpose(0, 2, 1))/2, (c1+c1.transpose(0, 2, 1))/2


def endpoint_stat(c0, c1, m, w):
    L = np.linalg.cholesky(c0)
    inv = np.linalg.solve(L, np.broadcast_to(np.eye(c0.shape[-1]), L.shape))
    R = inv @ c1 @ inv.transpose(0, 2, 1)
    ev = np.linalg.eigvalsh((R+R.transpose(0, 2, 1))/2)
    if np.any(ev <= 0):
        raise FloatingPointError("Nonpositive endpoint AI eigenvalue")
    return w*w/(4*m) * np.sum(np.log(ev)**2, axis=-1)


def walk_profile(walk, lags):
    return np.stack([
        np.mean(np.sum((walk[:, ell:]-walk[:, :-ell])**2, axis=(-2, -1)), axis=1)
        for ell in lags
    ], axis=1)


def theory_effective_dimension(n, distribution):
    p = n*(n+1)/2
    if distribution == "gaussian":
        return p
    # Student5: K=3 I_p + vec(I)vec(I)'.
    return (3*(p-1)+(3+n))**2 / (9*(p-1)+(3+n)**2)


def wilson(successes, total, z=norm.ppf(.975)):
    phat = successes/total
    den = 1+z*z/total
    center = (phat+z*z/(2*total))/den
    radius = z*np.sqrt(phat*(1-phat)/total+z*z/(4*total*total))/den
    return center-radius, center+radius


def summarize_joint(frame, cfg):
    rows = []
    _, _, A = lag_constants(cfg["lags"])
    cutoff = norm.ppf(1-cfg["nominal_level"]/2)
    for (dist, m, w), g in frame.groupby(["distribution", "increments", "window"], sort=False):
        row = dict(distribution=dist, increments=m, window=w, replications=len(g),
                   mean_alpha=g.alpha.mean(), sd_alpha=g.alpha.std(ddof=1),
                   oracle_effective_dimension=theory_effective_dimension(cfg["dimension"], dist),
                   mean_effective_dimension=g.effective_dimension.mean(),
                   median_effective_dimension=g.effective_dimension.median(),
                   q10_effective_dimension=g.effective_dimension.quantile(.1),
                   q90_effective_dimension=g.effective_dimension.quantile(.9),
                   scaled_transfer_rmse=np.sqrt(np.mean(g.scaled_transfer_error**2)),
                   scaled_transfer_mean=g.scaled_transfer_error.mean(),
                   mean_scaled_profile_transfer=g.scaled_profile_transfer.mean())
        for zcol in ["z_student", "z_gaussian", "z_oracle_distribution"]:
            z = g[zcol].to_numpy()
            reject = np.abs(z)>cutoff
            row.update({zcol+"_mean":z.mean(), zcol+"_sd":z.std(ddof=1),
                        zcol+"_q025":np.quantile(z,.025),
                        zcol+"_q50":np.quantile(z,.5),
                        zcol+"_q975":np.quantile(z,.975),
                        zcol+"_rejection":reject.mean(),
                        zcol+"_rejection_mcse":np.sqrt(reject.mean()*(1-reject.mean())/len(g))})
            row[zcol+"_rejection_lo"], row[zcol+"_rejection_hi"] = wilson(reject.sum(), len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_local(frame):
    rows = []
    for (m,w,a),g in frame.groupby(["increments","window","amplitude"], sort=False):
        row=dict(increments=m, window=w, amplitude=a, replications=len(g),
                 predicted_slope_power=g.predicted_slope_power.iloc[0],
                 predicted_sqrt_m_mean=g.predicted_sqrt_m_mean.iloc[0],
                 empirical_sqrt_m_mean=np.sqrt(m)*(g.alpha.mean()-1),
                 mean_alpha=g.alpha.mean(),
                 sd_alpha=g.alpha.std(ddof=1),
                 mean_effective_dimension=g.effective_dimension.mean())
        for col in ["reject_gaussian", "reject_student", "reject_endpoint"]:
            prob=g[col].mean()
            row[col]=prob
            row[col+"_mcse"]=np.sqrt(prob*(1-prob)/len(g))
            row[col+"_lo"],row[col+"_hi"]=wilson(g[col].sum(),len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_endpoint(frame):
    rows=[]
    for (m,w,a),g in frame.groupby(["increments","window","amplitude"],sort=False):
        prob=g.reject_endpoint.mean()
        lo,hi=wilson(g.reject_endpoint.sum(),len(g))
        rows.append(dict(increments=m,window=w,amplitude=a,replications=len(g),
                         rejection=prob,rejection_mcse=np.sqrt(prob*(1-prob)/len(g)),
                         rejection_lo=lo,rejection_hi=hi,
                         predicted_power=g.predicted_power.iloc[0],
                         mean_statistic=g.statistic.mean()))
    return pd.DataFrame(rows)


def make_figures(cfg):
    joint=pd.read_csv(OUT/"joint_summary.csv")
    local=pd.read_csv(OUT/"local_power_summary.csv")
    endpoint=pd.read_csv(OUT/"local_endpoint_smallscale_summary.csv")
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"axes.titlesize":10,
                         "legend.fontsize":8,"pdf.fonttype":42,"ps.fonttype":42})
    colors={"gaussian":"#1764A0","student5":"#BD4F28"}
    fig,ax=plt.subplots(1,3,figsize=(11.2,3.35),layout="constrained")
    for dist,g in joint.groupby("distribution",sort=False):
        g=g.sort_values("increments");col=colors[dist];label="Gaussian" if dist=="gaussian" else r"Student $t_5$"
        y=g.z_student_rejection
        err=np.vstack([y-g.z_student_rejection_lo,g.z_student_rejection_hi-y])
        ax[0].errorbar(g.increments,y,yerr=err,color=col,marker="o",capsize=2,label=label+", estimated SE")
        ax[0].plot(g.increments,g.z_gaussian_rejection,color=col,marker="^",ls="--",label=label+", Gaussian SE")
        ax[1].plot(g.increments,g.median_effective_dimension,color=col,marker="o",label=label)
        ax[1].fill_between(g.increments,g.q10_effective_dimension,g.q90_effective_dimension,color=col,alpha=.12)
        ax[1].axhline(g.oracle_effective_dimension.iloc[0],color=col,ls="--",lw=1)
        ax[2].plot(g.increments,g.scaled_transfer_rmse,color=col,marker="o",label=label)
    ax[0].axhline(cfg["nominal_level"],color="black",ls=":",lw=1)
    ax[0].set(title="Two-sided null rejection",ylabel="Rejection frequency")
    ax[0].legend(loc="best")
    ax[1].set(title="Observable studentizer",ylabel="Effective dimension")
    ax[1].legend(loc="best")
    ax[2].set(title="Covariance-to-boundary transfer",
              ylabel=r"RMS of $\sqrt{m}(\widehat{\alpha}-\alpha_Z)$")
    ax[2].set_yscale("log");ax[2].legend(loc="best")
    for a in ax:
        a.set_xscale("log",base=2);a.set_xlabel("Number of increments, m")
        a.set_xticks(joint.increments.unique(),labels=joint.increments.unique())
        a.grid(alpha=.2)
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig_joint_inference_v2.{ext}",dpi=220)
    plt.close(fig)

    fig,ax=plt.subplots(1,3,figsize=(11.2,3.35),layout="constrained")
    palette=["#1764A0","#BD4F28","#2B8A57"]
    for color,(m,g) in zip(palette,local.groupby("increments",sort=True)):
        g=g.sort_values("amplitude")
        for panel,col in enumerate(["reject_gaussian","reject_student"]):
            y=g[col];err=np.vstack([y-g[col+"_lo"],g[col+"_hi"]-y])
            ax[panel].errorbar(g.amplitude,y,yerr=err,color=color,marker="o",capsize=2,label=f"m = {m}")
        e=endpoint[endpoint.increments==m].sort_values("amplitude")
        err=np.vstack([e.rejection-e.rejection_lo,e.rejection_hi-e.rejection])
        ax[2].errorbar(e.amplitude,e.rejection,yerr=err,color=color,marker="o",capsize=2,label=f"m = {m}")
    base=local[local.increments==local.increments.min()].sort_values("amplitude")
    for panel in [0,1]:
        ax[panel].plot(base.amplitude,base.predicted_slope_power,"k--",lw=1.5,label="Asymptotic power")
    base=endpoint[endpoint.increments==endpoint.increments.min()].sort_values("amplitude")
    ax[2].plot(base.amplitude,base.predicted_power,"k--",lw=1.5,label=r"Noncentral $\chi^2$ limit")
    ax[0].set_title(r"Slope: Gaussian SE, contrast $m^{-1/4}$")
    ax[1].set_title(r"Slope: estimated SE, contrast $m^{-1/4}$")
    ax[2].set_title(r"Endpoint: smaller contrast $m^{-1/2}$")
    for a in ax:
        a.set(xlabel=r"Contrast amplitude, $\|H\|_F$",ylabel="Rejection frequency",ylim=(0,1.04))
        a.grid(alpha=.2);a.legend(loc="best")
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"fig_local_power_v2.{ext}",dpi=220)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--figures-only",action="store_true")
    args=parser.parse_args()
    cfgpath=ROOT/"config/inference_v2.json";cfg=json.loads(cfgpath.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    if args.figures_only:
        make_figures(cfg);return
    if (OUT/"joint_execution_manifest.json").exists() and not args.force:
        raise SystemExit("Results already exist; use --force to rerun or --figures-only.")
    started=time.perf_counter()
    n=cfg["dimension"];p=n*(n+1)/2
    lags=np.array(cfg["lags"]);c,_,A=lag_constants(lags);beta=float(c@lags)
    sigmaG=np.sqrt(4*A/p)
    zupper=norm.ppf(1-cfg["nominal_level"])
    chiupper=chi2.ppf(1-cfg["nominal_level"],p)
    batchsize=cfg["batch_size"]
    snapshot=OUT/"joint_source_snapshot";snapshot.mkdir(exist_ok=True)
    for file in [Path(__file__),ROOT/"src/inference_v2.py",cfgpath]:
        shutil.copyfile(file,snapshot/file.name)
    source_hashes={file.name:sha(file) for file in snapshot.iterdir() if file.is_file()}
    manifest=dict(status="running",started_utc=datetime.now(timezone.utc).isoformat(),
                  seed=cfg["seed"],configuration_sha256=sha(cfgpath),
                  source_sha256=source_hashes,python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
                  batch_size=batchsize,student_core_chunk=2048,
                  lag_factor_A=A,lag_drift_factor_b=beta,sigma_gaussian=sigmaG,
                  parameter_selection="Fixed configuration; no outcome-based retuning.",
                  sample_coupling="Local amplitudes share Gaussian boundary draws and exact common-block statistics within replication clusters.",
                  non_gaussian_law="Elliptical multivariate Student t5 scaled to covariance I; finite fourth and infinite eighth return moments.",
                  Gaussian_common_block="Exact independent Gaussian sum and Wishart centered scatter via Bartlett decomposition.",
                  integer_off_by_one="m increments, m+1 covariance states, w+m returns.",
                  rows=[])
    (OUT/"joint_execution_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    joint_rows=[];local_rows=[];endpoint_rows=[]
    try:
        for di,dist in enumerate(cfg["joint_distributions"]):
            for regime in cfg["joint_regimes"]:
                m,w=regime["increments"],regime["window"];R=cfg["joint_replications"]
                oracle_eff=theory_effective_dimension(n,dist)
                oracle_sigma=np.sqrt(4*A/oracle_eff)
                for start in range(0,R,batchsize):
                    B=min(batchsize,R-start)
                    rng=np.random.default_rng(np.random.SeedSequence([cfg["seed"],101,di,m,start]))
                    if dist=="gaussian":
                        minus=rng.normal(size=(B,m,n));plus=rng.normal(size=(B,m,n))
                        core_sum,core_raw=gaussian_common(rng,B,w-m,n)
                    else:
                        minus=draw_t5(rng,B,m,n);plus=draw_t5(rng,B,m,n)
                        core_sum,core_raw=student_common(rng,B,w-m,n)
                    C,walk=covariance_path(minus,plus,core_sum,core_raw,w)
                    result=infer_ai(C,lags)
                    wp=walk_profile(walk,lags);alphaZ=profile_slope(wp,lags)
                    scaled=np.sqrt(m)*(result["alpha"]-alphaZ)
                    discrepancy=np.sqrt(m)*np.max(np.abs(w*w*result["profile"]/4-wp),axis=1)
                    for j in range(B):
                        joint_rows.append(dict(distribution=dist,increments=m,window=w,replicate=start+j,
                            alpha=result["alpha"][j],alpha_boundary=alphaZ[j],
                            sigma_estimate=result["sigma"][j],
                            effective_dimension=result["effective_dimension"][j],
                            oracle_effective_dimension=oracle_eff,
                            z_student=result["z_student"][j],z_gaussian=result["z_gaussian"][j],
                            z_oracle_distribution=np.sqrt(m)*(result["alpha"][j]-1)/oracle_sigma,
                            scaled_transfer_error=scaled[j],scaled_profile_transfer=discrepancy[j]))
                pd.DataFrame(joint_rows).to_csv(OUT/"joint_paths.csv",index=False)
                print(f"Joint {dist}: m={m}, w={w}, {R} paths complete; elapsed {time.perf_counter()-started:.1f}s",flush=True)
        joint=pd.DataFrame(joint_rows)
        summarize_joint(joint,cfg).to_csv(OUT/"joint_summary.csv",index=False)

        h=np.linspace(-1,1,n);h/=np.linalg.norm(h)
        for regime in cfg["joint_regimes"]:
            m,w=regime["increments"],regime["window"];R=cfg["local_replications"]
            for start in range(0,R,batchsize):
                B=min(batchsize,R-start)
                rng=np.random.default_rng(np.random.SeedSequence([cfg["seed"],201,m,start]))
                gm=rng.normal(size=(B,m,n));gp=rng.normal(size=(B,m,n))
                core_sum,core_raw=gaussian_common(rng,B,w-m,n)
                for amp in cfg["local_amplitudes"]:
                    delta=m**(-.25)*amp*h/2
                    if np.any(1-np.abs(delta)<=0):
                        raise ValueError("Local covariance blocks not positive definite")
                    minus=gm*np.sqrt(1-delta);plus=gp*np.sqrt(1+delta)
                    C,_=covariance_path(minus,plus,core_sum,core_raw,w)
                    result=infer_ai(C,lags)
                    endstat=endpoint_stat(C[:,0],C[:,-1],m,w)
                    shift=amp*amp*beta/(4*p)
                    power=float(norm.sf(zupper-shift/sigmaG))
                    for j in range(B):
                        local_rows.append(dict(increments=m,window=w,amplitude=amp,replicate=start+j,
                            alpha=result["alpha"][j],z_gaussian=result["z_gaussian"][j],
                            z_student=result["z_student"][j],
                            effective_dimension=result["effective_dimension"][j],
                            endpoint_statistic=endstat[j],
                            reject_gaussian=int(result["z_gaussian"][j]>zupper),
                            reject_student=int(result["z_student"][j]>zupper),
                            reject_endpoint=int(endstat[j]>chiupper),
                            predicted_sqrt_m_mean=shift,predicted_slope_power=power))
                    # The endpoint theorem's smaller m^-1/2 scale, same paired inputs.
                    delta=m**(-.5)*amp*h/2
                    c0,c1=endpoint_covariances(gm*np.sqrt(1-delta),gp*np.sqrt(1+delta),
                                              core_sum,core_raw,w)
                    endpoint=endpoint_stat(c0,c1,m,w)
                    epower=float(ncx2.sf(chiupper,p,amp*amp/4))
                    for j in range(B):
                        endpoint_rows.append(dict(increments=m,window=w,amplitude=amp,
                            replicate=start+j,statistic=endpoint[j],
                            reject_endpoint=int(endpoint[j]>chiupper),
                            predicted_power=epower,contrast_rate="m^-1/2"))
                if (start+B)%400==0:
                    print(f"Local power m={m}: {start+B}/{R} paired clusters; elapsed {time.perf_counter()-started:.1f}s",flush=True)
            pd.DataFrame(local_rows).to_csv(OUT/"local_power_paths.csv",index=False)
            pd.DataFrame(endpoint_rows).to_csv(OUT/"local_endpoint_smallscale_paths.csv",index=False)
            print(f"Local power: m={m}, w={w}, {R} paired clusters complete",flush=True)
        local=pd.DataFrame(local_rows);endpoint=pd.DataFrame(endpoint_rows)
        summarize_local(local).to_csv(OUT/"local_power_summary.csv",index=False)
        summarize_endpoint(endpoint).to_csv(OUT/"local_endpoint_smallscale_summary.csv",index=False)
        make_figures(cfg)
        if not np.isfinite(joint.select_dtypes("number").to_numpy()).all():
            raise FloatingPointError("Nonfinite joint diagnostic")
        if not np.isfinite(local.select_dtypes("number").to_numpy()).all():
            raise FloatingPointError("Nonfinite local-power diagnostic")
        outputs=[x for x in OUT.iterdir() if x.name in {
            "joint_paths.csv","joint_summary.csv","local_power_paths.csv","local_power_summary.csv",
            "local_endpoint_smallscale_paths.csv","local_endpoint_smallscale_summary.csv",
            "fig_joint_inference_v2.pdf","fig_joint_inference_v2.png",
            "fig_local_power_v2.pdf","fig_local_power_v2.png"}]
        manifest.update(status="completed",completed_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds=time.perf_counter()-started,
                        joint_paths=len(joint),local_paths=len(local),
                        local_endpoint_smallscale_paths=len(endpoint),
                        local_direction=h.tolist(),
                        minimum_local_covariance_eigenvalue=float(min(
                            (1-abs(m["increments"]**(-.25)*a*h/2)).min()
                            for m in cfg["joint_regimes"] for a in cfg["local_amplitudes"])),
                        output_sha256={x.name:sha(x) for x in outputs},
                        unresolved_paths=0,raw_draw_retention="Seeds, exact versions and source snapshots; no large raw-return archive.",
                        manuscript_scope="Null reference tests and specified local alternatives, not latent roughness confidence intervals.")
    except Exception as error:
        manifest.update(status="failed",error=str(error),traceback=traceback.format_exc(),
                        elapsed_seconds=time.perf_counter()-started)
        raise
    finally:
        (OUT/"joint_execution_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(pd.read_csv(OUT/"joint_summary.csv").to_string(index=False),flush=True)
    print(pd.read_csv(OUT/"local_power_summary.csv")[
        ["increments","amplitude","reject_gaussian","reject_student","reject_endpoint","predicted_slope_power"]].to_string(index=False),flush=True)
    print(f"Joint/local experiments and figures completed in {manifest['elapsed_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    main()
