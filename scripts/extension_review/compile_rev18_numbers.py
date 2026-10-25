"""Compile every rev18 manuscript number from evaluation outputs (sealed set, success >= 0.90)."""
import csv, json, statistics as st
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[2]; E=ROOT/"results/extension_review/rev18/eval"; R17=ROOT/"results/extension_review/rev17"
A=json.loads((ROOT/"reports/extension_review/rev18/rev18_analysis.json").read_text())
def ag(p): return json.loads((Path(p)/"aggregate_metrics.json").read_text())
def summ(vals):
    n=len(vals); k=sum(v>=0.90 for v in vals)
    lo=stats.beta.ppf(0.025,k,n-k+1) if k>0 else 0.0; hi=stats.beta.ppf(0.975,k+1,n-k) if k<n else 1.0
    return {"mean":st.mean(vals),"sd":st.stdev(vals),"k":k,"n":n,"cp":[lo,hi],"seeds":vals}
def seal(prefix,seeds=range(5)): return [ag(E/"sealed"/f"{prefix}_seed{s}")["mean_interception_rate"] for s in seeds]
out={"analysis":A}
k2_500=[0.8335,0.8600,0.9388,0.7460,0.8689]  # archived sealed k=2 (rev12)
# exact unrounded from rev12 sealed exports if present
out["agg_table"]={
 "mean":{"k1":summ(A["conditions"]["500k_mean_k1"]["seeds"]),"k2":summ(k2_500),"k4":summ(A["conditions"]["500k_mean_k4"]["seeds"]),"all":summ(A["conditions"]["500k_mean_all"]["seeds"])},
 "sum":{b:summ([ag(R17/"trained/sealed"/f"rev17_agg_sum_{b}_final_seed{s}")["mean_interception_rate"] for s in range(5)]) for b in ("k2","k4","all")},
 "max":{"k2":summ([ag(R17/"trained/sealed"/f"rev17_agg_max_k2_final_seed{s}")["mean_interception_rate"] for s in range(5)]),
        "k4":summ(A["conditions"]["500k_max_k4"]["seeds"]),"all":summ(A["conditions"]["500k_max_all"]["seeds"])},
 "attention":{b:summ(seal(f"rev18_agg_att_{b}_final")) for b in ("k2","k4","all")}}
out["priors"]={f"{p}_k{k}":summ(seal(f"rev18_prior_{p}_k{k}_final")) for p in ("urgency","intercept","doctrine") for k in (1,2)}
out["priors"]["contact_k1"]=summ([0.9810,0.9722,0.9864,0.9802,0.9671]); out["priors"]["contact_k2"]=summ(k2_500)
out["tuning"]={"k4_default_500k":summ(A["conditions"]["500k_mean_k4"]["seeds"][:5]),"all_default_500k":summ(A["conditions"]["500k_mean_all"]["seeds"][:5]),
 "k4_tuned_500k":summ([ag(R17/"trained/sealed"/f"rev17_hp_k4_lr1e4_ent003_500k_seed{s}")["mean_interception_rate"] for s in range(5)]),
 "all_tuned_500k":summ([ag(R17/"trained/sealed"/f"rev17_hp_all_lr1e4_ent003_500k_seed{s}")["mean_interception_rate"] for s in range(5)]),
 "k4_tuned_5m":summ([ag(R17/"trained5m/sealed"/f"hp_k4_seed{s}")["mean_interception_rate"] for s in range(5)]),
 "all_tuned_5m":summ([ag(R17/"trained5m/sealed"/f"hp_all_seed{s}")["mean_interception_rate"] for s in range(5)]),
 "k4_default_5m":summ(A["conditions"]["5M_mean_k4"]["seeds"][:5]),"all_default_5m":summ(A["conditions"]["5M_mean_all"]["seeds"][:5])}
out["strict"]={"k2":summ(seal("rev18_strict_k2_final")),"k1":summ(seal("kbs_strict_local_k1_final"))}
out["nobridge"]={b:summ(seal(f"rev18_nobridge_{b}_700k")) for b in ("k1","k2","k4","all")}
out["baselines500k_seeds012"]={p:seal(p,range(3)) for p in ("stage3_magat_inspired_final","stage3_casec_inspired_final","rev18_hp_casec_lr3e4_ent003_500k")}
# gradient norm (common test, 5 seeds)
G=ROOT/"results/extension_review/rev18/gradnorm_common"
gn={}
for b,d in (("k4","kbs_topk_k4_final"),("all","kbs_topk_all_valid_final")):
    for lab,run in (("0.5",d),("2",f"rev18_gn2_{b}_500k"),("10",f"rev18_gn10_{b}_500k")):
        rows=[ag(G/f"{run}_seed{s}") for s in range(5)]
        v=[r["mean_interception_rate"] for r in rows]; dist=[r["mean_total_distance_traveled"] for r in rows]
        gn[f"{b}_{lab}"]={"mean":st.mean(v),"sd":st.stdev(v),"stationary":sum(i<0.3 and dd<800 for i,dd in zip(v,dist)),"seeds":v}
out["gradnorm"]=gn
# scripted info-matched
H=ROOT/"results/extension_review/rev18/heuristics"; sc={}
for d in sorted(H.iterdir()):
    f=d/"comparison_summary.json"
    if f.exists() and d.name!="common_check":
        sc[d.name]={r["policy"]:{"interception":r["mean_interception_rate"],"boundary":r["mean_boundary_contact_fraction"],"contact":r["mean_collision_contact_fraction"],"perfect":r["perfect_defense_rate"]} for r in json.load(open(f))}
out["scripted_local"]=sc
# OOD basis: k4 5M mean vs privileged scripted lead (unrounded)
ev=json.loads((ROOT/"reports/extension_review/rev17/rev17_evidence.json").read_text())
out["ood_k4_vs_privileged"]={c:{"k4":ev["ood_5m_selected"][c]["k4"]["mean_interception_rate"]["mean"],"lead":ev["heuristics"]["ood_"+c]["hungarian_lead"]["mean_interception_rate"],
   "local_doctrine":sc["ood_"+c]["local_doctrine_lead_tuned"]["interception"],"local_nearest":sc["ood_"+c]["local_nearest_lead_tuned"]["interception"]} for c in ev["ood_5m_selected"]}
(ROOT/"reports/extension_review/rev18/rev18_numbers.json").write_text(json.dumps(out,indent=1,default=float))
P=lambda d: f"{d['mean']:.3f} ({d['sd']:.3f}), {d['k']}/{d['n']}"
for k,v in out["agg_table"].items(): print("agg",k,{b:P(x) for b,x in v.items()})
for k,v in out["priors"].items(): print("prior",k,P(v))
for k,v in out["tuning"].items(): print("tune",k,P(v))
print("strict",{k:P(v) for k,v in out["strict"].items()}); print("nobridge",{k:P(v) for k,v in out["nobridge"].items()})
for k,v in out["ood_k4_vs_privileged"].items(): print("ood",k,{a:round(b,4) for a,b in v.items()})
