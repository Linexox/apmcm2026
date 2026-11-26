"""Q2 signal-degradation models and effective communication distances."""
from __future__ import annotations
import csv, math, shutil
from pathlib import Path
from typing import Iterable
try:
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 import numpy as np
 from scipy.optimize import curve_fit, brentq
 from scipy.stats import spearmanr
except ModuleNotFoundError as exc:
 missing = exc.name or "a scientific Python package"
 raise RuntimeError(
  "Q2 requires numpy, scipy, and matplotlib. The system Python is missing "
  f"{missing}. Use the supported bundled runtime with "
  "MPLCONFIGDIR=/tmp/apmcm-mpl "
  "PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps "
  "python3 -m apmcm2026.q2_solver, or install the declared runtime dependencies."
 ) from exc
from .io_utils import propagation_matrix_to_long, raw_data_paths, read_csv_table

SEED=2026; BOOTSTRAPS=1000
CALL_TYPES=("flat","mod","tv")
METRICS=("spectrogram","amplitude_spectrum","amplitude_envelope")
DISTANCES=np.array([4.,8.,16.,32.,64.,128.,256.])
THRESHOLDS=(("potential",.5),("general",.6),("reliable",.7))
FILE_KEYS={
 ("flat","spectrogram"):"Data03_correlation1m_flat_call_spectrogram.csv",
 ("mod","spectrogram"):"Data04_correlation1m_modulated_call_spectrogram.csv",
 ("tv","spectrogram"):"Data05_correlation1m_twovoice_call_spectrogram.csv",
 ("flat","amplitude_spectrum"):"Data06_correlation1m_flat_call_amplitude_spectrum.csv",
 ("mod","amplitude_spectrum"):"Data07_correlation1m_modulated_call_amplitude_spectrum.csv",
 ("tv","amplitude_spectrum"):"Data08_correlation1m_twovoice_call_amplitude_spectrum.csv",
 ("flat","amplitude_envelope"):"Data09_correlation1m_flat_call_envelope.csv",
 ("mod","amplitude_envelope"):"Data10_correlation1m_modulated_call_envelope.csv",
 ("tv","amplitude_envelope"):"Data11_correlation1m_twovoice_call_envelope.csv",
}

def write_csv(path:Path, fields:list[str], rows:Iterable[dict]):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_data(root:Path):
 paths=raw_data_paths(root); records=[]; raw={}; inventory=[]
 for (call,metric),filename in FILE_KEYS.items():
  table=read_csv_table(paths.raw_dir/filename); long=propagation_matrix_to_long(table,call_type=call,metric=metric); by={}
  for rec in long:
   if rec.correlation is not None:
    records.append({"call_type":call,"metric":metric,"distance_m":rec.distance_m,"replicate":rec.replicate,"correlation":rec.correlation,"source_file":filename})
    by.setdefault(rec.distance_m,[]).append(rec.correlation)
  for d,a in by.items(): raw[(call,metric,d)]=np.asarray(a,float)
  vals=[r["correlation"] for r in records if r["source_file"]==filename]
  counts = ";".join(f"{int(d)}m={len(a)}" for d, a in sorted(by.items()))
  inventory.append({"file":filename,"call_type":call,"metric":metric,"n_rows":len(table.rows),"n_long":len(long),"distance_values":"4,8,16,32,64,128,256","min_correlation":min(vals),"max_correlation":max(vals),"duplicate_structure":counts})
 return records,raw,inventory

def composite(raw,call,w):
 return np.array([sum(w[j]*np.mean(raw[(call,METRICS[j],float(d))]) for j in range(3)) for d in DISTANCES])

def diagnostics(raw,tables):
 rows=[]
 for c in CALL_TYPES:
  for m in METRICS:
   y=np.array([np.mean(raw[(c,m,float(d))]) for d in DISTANCES]); rho,p=spearmanr(DISTANCES,y)
   rows.append({"call_type":c,"metric":m,"spearman_distance_mean":rho,"p_value":p,"strict_decrease_count":int(np.sum(np.diff(y)<0)),"nonmonotone_steps":int(np.sum(np.diff(y)>=0)),"mean_at_4m":y[0],"mean_at_256m":y[-1]})
 write_csv(tables/"monotonicity.csv",["call_type","metric","spearman_distance_mean","p_value","strict_decrease_count","nonmonotone_steps","mean_at_4m","mean_at_256m"],rows)
 v={m:np.concatenate([raw[(c,m,float(d))] for c in CALL_TYPES for d in DISTANCES]) for m in METRICS}; mat=np.corrcoef(np.vstack([v[m] for m in METRICS])); cr=[{"metric_1":METRICS[i],"metric_2":METRICS[j],"pearson_r":mat[i,j]} for i in range(3) for j in range(3)]
 write_csv(tables/"metric_correlation.csv",["metric_1","metric_2","pearson_r"],cr); return mat

def make_summaries(records,raw,inventory,tables):
 write_csv(tables/"propagation_long.csv",["call_type","metric","distance_m","replicate","correlation","source_file"],records)
 rows=[]
 for c in CALL_TYPES:
  for m in METRICS:
   for d in DISTANCES:
    a=raw[(c,m,float(d))]; rows.append({"call_type":c,"metric":m,"distance_m":int(d),"n":len(a),"mean":np.mean(a),"std":np.std(a,ddof=1),"se":np.std(a,ddof=1)/math.sqrt(len(a)),"median":np.median(a),"min":np.min(a),"max":np.max(a)})
 write_csv(tables/"summary_by_distance.csv",["call_type","metric","distance_m","n","mean","std","se","median","min","max"],rows)
 write_csv(tables/"data_inventory.csv",["file","call_type","metric","n_rows","n_long","distance_values","min_correlation","max_correlation","duplicate_structure"],inventory)

def get_weights(raw,tables):
 X=np.array([[np.mean(raw[(c,m,float(d))]) for m in METRICS] for c in CALL_TYPES for d in DISTANCES]); lo,hi=X.min(0),X.max(0); Z=(X-lo)/np.where(hi>lo,hi-lo,1); sd=np.std(Z,0,ddof=1); R=np.corrcoef(Z,rowvar=False); contrast=sd*np.sum(1-R,axis=1); critic=contrast/contrast.sum()
 rows=[]
 for s,w in (("equal",np.ones(3)/3),("critic",critic)):
  for m,v in zip(METRICS,w): rows.append({"scenario":s,"metric":m,"weight":v,"method":"equal_weight" if s=="equal" else "CRITIC_minmax"})
 write_csv(tables/"weights.csv",["scenario","metric","weight","method"],rows)
 write_csv(tables/"critic_normalization.csv",["metric","min","max","sd_normalized","contrast"],[{"metric":m,"min":lo[i],"max":hi[i],"sd_normalized":sd[i],"contrast":contrast[i]} for i,m in enumerate(METRICS)])
 return {"equal":np.ones(3)/3,"critic":critic}

def leave_one_distance(raw,tables):
 rows=[]
 for hold_i,hold_d in enumerate(DISTANCES):
  train=np.arange(len(DISTANCES))!=hold_i
  train_distances=DISTANCES[train]
  X=np.array([[np.mean(raw[(c,m,float(d))]) for m in METRICS] for c in CALL_TYPES for d in DISTANCES[train]])
  lo,hi=X.min(0),X.max(0); z=(X-lo)/np.where(hi>lo,hi-lo,1)
  sd=np.std(z,0,ddof=1); corr=np.corrcoef(z,rowvar=False); contrast=sd*np.sum(1-corr,axis=1); w=contrast/contrast.sum()
  if hold_d < train_distances.min():
   domain_relation="below_training_domain"; extrapolation="yes"
  elif hold_d > train_distances.max():
   domain_relation="above_training_domain"; extrapolation="yes"
  else:
   domain_relation="within_training_domain"; extrapolation="no"
  for c in CALL_TYPES:
   y=np.array([np.dot(w,[np.mean(raw[(c,m,float(d))]) for m in METRICS]) for d in DISTANCES])
   best,_=fit_best(y[train],train_distances)
   observed=y[hold_i]; predicted=float(MODELS[best["model"]][0](hold_d,*best["params"]))
   rows.append({"call_type":c,"heldout_distance_m":hold_d,"observed_F":observed,"predicted_F":predicted,"error":predicted-observed,"absolute_error":abs(predicted-observed),"selected_model":best["model"],"training_distances_m":";".join(str(int(d)) for d in train_distances),"training_min_m":train_distances.min(),"training_max_m":train_distances.max(),"domain_relation":domain_relation,"extrapolation":extrapolation,"weight_spectrogram":w[0],"weight_amplitude_spectrum":w[1],"weight_amplitude_envelope":w[2]})
 write_csv(tables/"leave_one_distance_errors.csv",["call_type","heldout_distance_m","observed_F","predicted_F","error","absolute_error","selected_model","training_distances_m","training_min_m","training_max_m","domain_relation","extrapolation","weight_spectrogram","weight_amplitude_spectrum","weight_amplitude_envelope"],rows)
 summary=[]
 for c in CALL_TYPES:
  a=np.array([r["absolute_error"] for r in rows if r["call_type"]==c])
  signed=np.array([r["error"] for r in rows if r["call_type"]==c])
  summary.append({"call_type":c,"n_holdouts":len(a),"mae":np.mean(a),"rmse":np.sqrt(np.mean(a*a)),"mean_error":np.mean(signed),"max_absolute_error":np.max(a)})
 write_csv(tables/"leave_one_distance_error_summary.csv",["call_type","n_holdouts","mae","rmse","mean_error","max_absolute_error"],summary)
 distance_summary=[]
 for hold_d in DISTANCES:
  subset=[r for r in rows if r["heldout_distance_m"]==hold_d]
  errors=np.array([r["error"] for r in subset]); absolute=np.abs(errors)
  distance_summary.append({"heldout_distance_m":hold_d,"n_call_types":len(subset),"mae":np.mean(absolute),"rmse":np.sqrt(np.mean(errors*errors)),"mean_error":np.mean(errors),"max_absolute_error":np.max(absolute),"domain_relation":subset[0]["domain_relation"],"extrapolation":subset[0]["extrapolation"]})
 write_csv(tables/"leave_one_distance_error_summary_by_distance.csv",["heldout_distance_m","n_call_types","mae","rmse","mean_error","max_absolute_error","domain_relation","extrapolation"],distance_summary)
 return rows,summary,distance_summary

def f_exp(d,c,k): return c+(1-c)*np.exp(-k*(np.asarray(d)-4))
def f_power(d,a,b): return a*np.asarray(d)**(-b)
def f_log(d,a,b): return a-b*np.log(np.asarray(d)/4)
MODELS={"asymptotic_exponential":(f_exp,[.2,.01],([0,1e-7],[1,5])),"power_law":(f_power,[1,.1],([1e-6,1e-7],[10,5])),"log_linear":(f_log,[.8,.1],([-2,0],[2,5]))}

def fit_model(name,y,distances=DISTANCES):
 fun,p0,bounds=MODELS[name]
 try:
  distances=np.asarray(distances,float); y=np.asarray(y,float)
  p,_=curve_fit(fun,distances,y,p0=p0,bounds=bounds,maxfev=20000); pred=fun(distances,*p); res=y-pred; rss=np.sum(res**2); n=len(y); q=len(p); rmse=np.sqrt(rss/n); tss=np.sum((y-y.mean())**2); r2=1-rss/tss if tss else np.nan; aic=n*np.log(max(rss/n,1e-15))+2*q; aicc=aic+2*q*(q+1)/max(n-q-1,1); bic=n*np.log(max(rss/n,1e-15))+q*np.log(n)
  return {"model":name,"params":p,"pred":pred,"resid":res,"rmse":rmse,"r2":r2,"aicc":aicc,"bic":bic,"failed":False}
 except Exception:
  return {"model":name,"params":np.full(2,np.nan),"pred":np.full(len(distances),np.nan),"resid":np.full(len(distances),np.nan),"rmse":np.nan,"r2":np.nan,"aicc":np.inf,"bic":np.inf,"failed":True}

def fit_best(y,distances=DISTANCES):
 allfits=[fit_model(n,y,distances) for n in MODELS]; return min(allfits,key=lambda z:z["aicc"]),allfits

def threshold_distance(fit,theta):
 if fit["failed"]: return np.nan
 fun=MODELS[fit["model"]][0]; p=fit["params"]
 if float(fun(4,*p))<theta or (fit["model"]=="asymptotic_exponential" and p[0]>=theta): return np.nan
 def g(x): return float(fun(x,*p)-theta)
 hi=256.
 while hi<1e8 and g(hi)>0: hi*=2
 if g(hi)>0:return np.nan
 try:return float(brentq(g,4,hi))
 except Exception:return np.nan

def fit_outputs(raw,w,tables,plot_data):
 selected={}; fitrows=[]; predrows=[]; eff=[]
 for c in CALL_TYPES:
  y=composite(raw,c,w); best,allfits=fit_best(y); selected[c]=best
  for fit in allfits:
   for j,v in enumerate(fit["params"]): fitrows.append({"call_type":c,"model":fit["model"],"parameter":f"p{j+1}","value":v,"rmse":fit["rmse"],"r2":fit["r2"],"aicc":fit["aicc"],"bic":fit["bic"],"selected":"yes" if fit is best else "no","fit_failed":fit["failed"]})
  for d,o,p,r in zip(DISTANCES,y,best["pred"],best["resid"]): predrows.append({"call_type":c,"distance_m":d,"observed_F":o,"fitted_F":p,"residual":r,"selected_model":best["model"]})
  for lev,t in THRESHOLDS: eff.append({"scenario":"critic","call_type":c,"threshold_level":lev,"theta":t,"distance_m":threshold_distance(best,t),"model":best["model"]})
 write_csv(tables/"model_fit_metrics.csv",["call_type","model","parameter","value","rmse","r2","aicc","bic","selected","fit_failed"],fitrows); write_csv(tables/"fit_predictions_residuals.csv",["call_type","distance_m","observed_F","fitted_F","residual","selected_model"],predrows); write_csv(tables/"effective_distances.csv",["scenario","call_type","threshold_level","theta","distance_m","model"],eff)
 curve_rows=[]
 for c in CALL_TYPES:
  fit=selected[c]; fun=MODELS[fit["model"]][0]
  for d in np.geomspace(4,256,120): curve_rows.append({"call_type":c,"distance_m":d,"observed_F":np.nan,"fitted_F":fun(d,*fit["params"]),"model":fit["model"]})
  curve_rows.extend({"call_type":r["call_type"],"distance_m":r["distance_m"],"observed_F":r["observed_F"],"fitted_F":r["fitted_F"],"model":r["selected_model"]} for r in predrows)
 write_csv(plot_data/"decay_curves.csv",["call_type","distance_m","observed_F","fitted_F","model"],curve_rows); write_csv(plot_data/"residuals.csv",["call_type","distance_m","residual","model"],[{"call_type":r["call_type"],"distance_m":r["distance_m"],"residual":r["residual"],"model":r["selected_model"]} for r in predrows]); return selected

def bootstrap(raw,selected,w,tables):
 rng=np.random.default_rng(SEED); out=[]
 for c in CALL_TYPES:
  vals={lev:[] for lev,_ in THRESHOLDS}; fail={lev:0 for lev,_ in THRESHOLDS}
  for _ in range(BOOTSTRAPS):
   means=[]
   for d in DISTANCES:
    x=[]
    for m in METRICS:
     a=raw[(c,m,float(d))]; x.append(np.mean(a[rng.integers(0,len(a),len(a))]))
    means.append(np.dot(w,x))
   fit=fit_model(selected[c]["model"],np.asarray(means))
   for lev,t in THRESHOLDS:
    z=threshold_distance(fit,t)
    if np.isfinite(z):vals[lev].append(z)
    else:fail[lev]+=1
  for lev,t in THRESHOLDS:
   a=np.asarray(vals[lev]); out.append({"call_type":c,"threshold_level":lev,"theta":t,"bootstrap_n":BOOTSTRAPS,"valid_n":len(a),"failed_n":fail[lev],"distance_median":np.median(a) if len(a) else np.nan,"ci95_low":np.percentile(a,2.5) if len(a) else np.nan,"ci95_high":np.percentile(a,97.5) if len(a) else np.nan})
 write_csv(tables/"bootstrap_effective_distances.csv",["call_type","threshold_level","theta","bootstrap_n","valid_n","failed_n","distance_median","ci95_low","ci95_high"],out); return out

def sensitivity(raw,critic,tables):
 scenarios=[("equal",np.ones(3)/3),("critic",critic)]
 for j,m in enumerate(METRICS):
  for direction,mult in (("minus20",.8),("plus20",1.2)):
   v=critic.copy();v[j]*=mult;v/=v.sum();scenarios.append((f"critic_{m}_{direction}",v))
 rows=[]
 for name,w in scenarios:
  dist={}
  for c in CALL_TYPES:
   best,_=fit_best(composite(raw,c,w));dist[c]={lev:threshold_distance(best,t) for lev,t in THRESHOLDS}
  for lev,t in THRESHOLDS:
   ordered=sorted(CALL_TYPES,key=lambda c:(-(dist[c][lev] if np.isfinite(dist[c][lev]) else -np.inf),c))
   for rank,c in enumerate(ordered,1): rows.append({"scenario":name,"threshold_level":lev,"theta":t,"call_type":c,"distance_m":dist[c][lev],"rank":rank,"weights":";".join(f"{x:.4f}" for x in w)})
 write_csv(tables/"sensitivity_weights_thresholds.csv",["scenario","threshold_level","theta","call_type","distance_m","rank","weights"],rows)
 stab=[]
 for lev,_ in THRESHOLDS:
  sub=[r for r in rows if r["threshold_level"]==lev]
  for c in CALL_TYPES: stab.append({"threshold_level":lev,"call_type":c,"rank1_fraction":sum(r["call_type"]==c and r["rank"]==1 for r in sub)/len(scenarios),"rank2_fraction":sum(r["call_type"]==c and r["rank"]==2 for r in sub)/len(scenarios),"rank3_fraction":sum(r["call_type"]==c and r["rank"]==3 for r in sub)/len(scenarios)})
 write_csv(tables/"ranking_stability.csv",["threshold_level","call_type","rank1_fraction","rank2_fraction","rank3_fraction"],stab);return rows,stab

def make_figures(raw,selected,w,figures):
 fig,ax=plt.subplots(figsize=(9,6))
 for c in CALL_TYPES:
  y=composite(raw,c,w);fit=selected[c];grid=np.geomspace(4,256,120);fun=MODELS[fit["model"]][0];ax.plot(grid,fun(grid,*fit["params"]),label=f"{c} ({fit['model']})");ax.scatter(DISTANCES,y,s=24)
 ax.set_xscale("log",base=2);ax.set_xlabel("Distance (m, first observed 4 m)");ax.set_ylabel("Composite fidelity F(d)");ax.set_ylim(0,1);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figures/"decay_curves.png",dpi=180);plt.close(fig)

def write_delivery(out,ws,selected,boot_rows,sens_rows,holdout_rows,holdout_call_summary,holdout_distance_summary):
 tables=out/"tables"; delivery=out/"DELIVERY_q2.md"
 effective=list(csv.DictReader((tables/"effective_distances.csv").open(encoding="utf-8")))
 distance={(r["call_type"],r["threshold_level"]):float(r["distance_m"]) for r in effective}
 boot={(r["call_type"],r["threshold_level"]):r for r in boot_rows}
 model_lines=[]; distance_lines=[]
 for c in CALL_TYPES:
  fit=selected[c]
  model_lines.append(f"| {c} | {fit['model']} | {fit['params'][0]:.6f}, {fit['params'][1]:.6f} | {fit['rmse']:.4f} | {fit['r2']:.4f} | {fit['aicc']:.3f} |")
  bp=boot[(c,"potential")]; br=boot[(c,"reliable")]
  distance_lines.append(f"| {c} | {distance[(c,'potential')]:.1f} ({float(bp['ci95_low']):.1f}–{float(bp['ci95_high']):.1f}) | {distance[(c,'general')]:.1f} | {distance[(c,'reliable')]:.1f} ({float(br['ci95_low']):.1f}–{float(br['ci95_high']):.1f}) |")
 descriptions={
  "bootstrap_effective_distances.csv":"叫声×阈值的 Bootstrap 中位距离、95% percentile CI 和失败数",
  "critic_normalization.csv":"三指标 min–max 范围、标准差与 CRITIC 对比度",
  "data_inventory.csv":"九个原始文件的映射、范围、长表行数和各距离重复数",
  "effective_distances.csv":"CRITIC 综合保真度的三层阈值反函数距离",
  "fit_predictions_residuals.csv":"每类叫声七个观测距离的 F(d)、拟合值和残差",
  "metric_correlation.csv":"三种相关性指标的 Pearson 相关矩阵长表",
  "model_fit_metrics.csv":"三类叫声×三种模型的参数、RMSE、R²、AICc、BIC",
  "monotonicity.csv":"指标均值随距离的 Spearman 趋势和非单调步数",
  "propagation_long.csv":"每条原始重复记录的叫声、指标、距离和相关系数",
  "ranking_stability.csv":"各阈值下三类叫声在权重情景中的名次占比",
  "sensitivity_weights_thresholds.csv":"等权、CRITIC 和 ±20% 权重扰动下的距离与名次",
  "summary_by_distance.csv":"叫声×指标×距离的 n、均值、标准差、SE、分位数与范围",
  "weights.csv":"等权和 CRITIC 的三指标权重，和为 1",
  "leave_one_distance_errors.csv":"逐类别逐距离内部留出误差；留出后重新计算 CRITIC 权重并仅用其余距离拟合/选模",
  "leave_one_distance_error_summary.csv":"逐类别内部留出误差汇总（MAE、RMSE、偏差和最大绝对误差）",
  "leave_one_distance_error_summary_by_distance.csv":"逐留出距离汇总误差及训练域内外标识",
 }
 table_index="\n".join(f"| `tables/{p.name}` | {descriptions[p.name]} |" for p in sorted(tables.glob("*.csv")))
 plot_descriptions={
  "composite_profiles.csv":"距离为横轴，等权与 CRITIC 综合保真度为纵轴",
  "decay_curves.csv":"距离为横轴，观测/拟合 F(d) 为纵轴",
  "residuals.csv":"距离为横轴，所选模型残差为纵轴",
 }
 plot_index="\n".join(f"| `plot_data/{p.name}` | {plot_descriptions[p.name]} |" for p in sorted((out/"plot_data").glob("*.csv")))
 critic_order={}
 for level in ("potential","general","reliable"):
  rows=[r for r in sens_rows if r["scenario"]=="critic" and r["threshold_level"]==level]
  critic_order[level]=">".join(r["call_type"] for r in sorted(rows,key=lambda r:int(r["rank"])))
 holdout_call_lines="\n".join(f"| {r['call_type']} | {r['n_holdouts']} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['mean_error']:.4f} | {r['max_absolute_error']:.4f} |" for r in holdout_call_summary)
 holdout_distance_lines="\n".join(f"| {r['heldout_distance_m']:.0f} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['mean_error']:.4f} | {r['domain_relation']} | {r['extrapolation']} |" for r in holdout_distance_summary)
 text=f"""# Q2 交付单：声音衰减建模与有效通信距离

## 核心数值结论

- **观测基准**：Data03–Data11 的首列实际为 4 m，后续为 8、16、32、64、128、256 m。文件名中的 `correlation1m` 表示参考录音，不表示存在 1 m 观测值，因此曲线和反函数距离均从 4 m 观测基准出发。
- **综合保真度**：CRITIC 权重为 spectrogram={ws['critic'][0]:.4f}、amplitude_spectrum={ws['critic'][1]:.4f}、amplitude_envelope={ws['critic'][2]:.4f}，等权重作为对照。\\(F(d)=\\sum_jw_j\\bar r_j(d)\\)，相关系数均值直接进入综合指标，CRITIC 的 min–max 仅用于估计信息量。
- **模型选择**：每类比较渐近指数、幂律和对数线性模型，按 AICc 选择，flat、mod、tv 均选择对数线性模型。
- **有效距离**：potential \\(\\theta=0.5\\) 下 flat/mod/tv 分别为 {distance[('flat','potential')]:.1f}/{distance[('mod','potential')]:.1f}/{distance[('tv','potential')]:.1f} m。reliable \\(\\theta=0.7\\) 下分别为 {distance[('flat','reliable')]:.1f}/{distance[('mod','reliable')]:.1f}/{distance[('tv','reliable')]:.1f} m。
- **不确定性**：固定种子 {SEED} 重抽样每个叫声、指标和距离的重复记录 {BOOTSTRAPS} 次，三类叫声和三个阈值均无失败拟合。

## 数据检查与指标构造

每个文件按 flat/mod/tv、spectrogram/amplitude_spectrum/amplitude_envelope 映射，原始重复记录保留在 `tables/propagation_long.csv`。范围、重复计数、距离均值单调性和三指标相关矩阵见 `data_inventory.csv`、`summary_by_distance.csv`、`monotonicity.csv` 和 `metric_correlation.csv`。raw 文件未写入。

综合保真度使用 \\(F(d)=\\sum_jw_j\\bar r_j(d)\\)，权重非负且和为 1。CRITIC 先对 21 个类别×距离均值按指标做 min–max 标准化，再用标准差与 \\(1-r\\) 的对比度计算权重，最终 F 使用原始相关性均值。

## 最终模型与阈值距离

对数线性模型为 \\(F(d)=a-b\\log(d/4)\\)，其中 \\(d\\) 为距离（m），\\(a\\) 为 4 m 基准保真度，\\(b\\ge0\\) 为衰减率，阈值反函数为 \\(d_\\theta=4\\exp((a-\\theta)/b)\\)。阈值是识别情景假设，不是已观测标签。

| 叫声 | 选择模型 | 参数 | RMSE | R² | AICc |
| --- | --- | --- | ---: | ---: | ---: |
{chr(10).join(model_lines)}

| 叫声 | potential 0.5 距离（95% CI） | general 0.6 距离 | reliable 0.7 距离（95% CI） |
| --- | ---: | ---: | ---: |
{chr(10).join(distance_lines)}

## 权重与阈值敏感性

| 阈值 | CRITIC 排名 |
| --- | --- |
| potential | {critic_order['potential']} |
| general | {critic_order['general']} |
| reliable | {critic_order['reliable']} |

8 个权重情景包含等权、CRITIC 和三个指标各自 ±20% 后归一化的情景。potential 排名在所有情景均为 tv > mod > flat。reliable 下 mod 始终第 1，flat 与 tv 在第 2、3 名之间交换。完整结果见 `sensitivity_weights_thresholds.csv` 与 `ranking_stability.csv`。

## 文件索引与作图指南

| 文件 | 内容 |
| --- | --- |
{table_index}

| 文件 | 用途 |
| --- | --- |
{plot_index}

`decay_curves.csv` 以距离为横轴、F(d) 为纵轴，推荐对数横轴折线图。`residuals.csv` 以距离为横轴、残差为纵轴，推荐残差散点图。`composite_profiles.csv` 可比较等权与 CRITIC 曲线。

## 局部异常与敏感性规律

flat 和 mod 的指标均呈显著负 Spearman 趋势，但存在非严格下降步。tv 的 spectrogram 与 amplitude_spectrum 趋势检验 p 值较大，均值曲线整体下降但远距离波动更强。amplitude_envelope 的 CRITIC 权重最高。阈值从 0.6 提高到 0.7 后三类距离均收缩，mod 的 reliable 距离仍最长。

### 边界条件与局限性

观测距离只有 4–256 m，超出观测范围的阈值距离依赖模型外推。拟合使用各距离观测均值，重复记录不确定性通过 Bootstrap 传播。未观测的 1 m 点不参与拟合。相关性阈值代表识别情景假设，不能直接解释为已标注的行为识别事件。

## 内部距离留出验证

留一距离检验同时留出同一个距离的 flat、mod、tv 三类叫声和三个相关性指标。每个折只用其余六个距离重新计算 CRITIC 权重、拟合并按 AICc 选择模型，再预测被留出距离。逐类别逐距离结果见 `leave_one_distance_errors.csv`。

| 叫声 | 留出距离数 | MAE | RMSE | 平均误差（预测−观测） | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
{holdout_call_lines}

| 留出距离（m） | MAE | RMSE | 平均误差（预测−观测） | 训练域关系 | 外推 |
| ---: | ---: | ---: | ---: | --- | --- |
{holdout_distance_lines}

4 m 和 256 m 留出时分别位于训练域下界之外和上界之外，属于外推。其余距离位于训练域内部。该检验是同一批 raw 记录的内部距离留出，不是独立海试。raw 元数据只能追溯到文件、叫声类别、相关性指标、距离和重复计数层级。结果不包含现场录音身份，也不含心理声学识别标签。
"""
 delivery.write_text(text,encoding="utf-8")

def main():
 root=Path(__file__).resolve().parents[2];out=root/"outputs/q2"
 if out.exists():shutil.rmtree(out)
 tables,plot_data,figures=out/"tables",out/"plot_data",out/"figures"
 for d in (tables,plot_data,figures):d.mkdir(parents=True,exist_ok=True)
 records,raw,inventory=load_data(root);make_summaries(records,raw,inventory,tables);diagnostics(raw,tables);ws=get_weights(raw,tables);holdout_rows,holdout_call_summary,holdout_distance_summary=leave_one_distance(raw,tables);selected=fit_outputs(raw,ws["critic"],tables,plot_data);boot_rows=bootstrap(raw,selected,ws["critic"],tables);sens_rows,_=sensitivity(raw,ws["critic"],tables);make_figures(raw,selected,ws["critic"],figures)
 write_csv(plot_data/"composite_profiles.csv",["call_type","distance_m","F_equal","F_critic"],[{"call_type":c,"distance_m":d,"F_equal":composite(raw,c,ws["equal"])[i],"F_critic":composite(raw,c,ws["critic"])[i]} for c in CALL_TYPES for i,d in enumerate(DISTANCES)])
 write_delivery(out,ws,selected,boot_rows,sens_rows,holdout_rows,holdout_call_summary,holdout_distance_summary)
 print(f"Q2 complete: records={len(records)}, files={len(FILE_KEYS)}, bootstrap={BOOTSTRAPS}")
if __name__=="__main__":main()
