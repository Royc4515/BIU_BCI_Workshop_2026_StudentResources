"""Evaluate the tug-of-war Composite Index (CI = .45 z(b/a) + .35 z(b/(a+t)) + .20 z(b/t)) and calibration transfer.
Usage: python ci_formula_evaluate.py <windows.pkl from ci_formula_extract.py>"""
import numpy as np, pandas as pd, sys
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
df = pd.read_pickle(sys.argv[1])
df = df[df.ptp <= 150].copy()
Lb, La, Lt = df.b25_mean, df.al_mean, df.th_mean
df["f1"] = Lb - La
df["f2"] = Lb - np.log10(10**La + 10**Lt)
df["f3"] = Lb - Lt
df["emg"] = (df.emg_AF7 + df.emg_AF8) / 2
df["hf"] = np.maximum(df.hf_AF7, df.hf_AF8)

out = []
for (pid, lab), g in df.groupby(["participant", "lab"]):
    rest = g[g.condition == "relaxation_video"]
    if len(rest) < 60: continue
    g = g.copy()
    for f in ("f1", "f2", "f3", "emg"):
        g["z" + f] = (g[f] - rest[f].mean()) / rest[f].std()
    g["CI"] = 0.45 * g.zf1 + 0.35 * g.zf2 + 0.20 * g.zf3
    g["emg_bad"] = g.zemg > 2.5           # spec's relative EMG gate
    out.append(g)
df = pd.concat(out)
clean = df[~df.emg_bad]
print("EMG-gate rejection (z>2.5) by condition:", df.groupby("condition").emg_bad.mean().round(2).to_dict())

print("\n[1] Components are redundant: within-participant r between z-components (median over participant-sessions)")
rs = clean.groupby(["participant", "lab"]).apply(lambda g: pd.Series({"f1~f2": g.zf1.corr(g.zf2), "f2~f3": g.zf2.corr(g.zf3), "f1~f3": g.zf1.corr(g.zf3), "CI~f2": g.CI.corr(g.zf2)}))
print(rs.median().round(2).to_dict())

print("\n[2] CI (spec formula) participant-level median z per condition (vs own relaxation):")
lv = clean.groupby(["participant", "lab", "condition"]).CI.median().groupby(["participant", "condition"]).mean().unstack()
print(lv.median().round(2).to_dict())
for a, b in (("n_back_hard", "n_back_easy"), ("stroop_hard", "stroop_easy"), ("n_back_hard", "relaxation_video"), ("stroop_hard", "relaxation_video"), ("arithmetix_hard", "relaxation_video")):
    d = (lv[a] - lv[b]).dropna()
    print(f"   {a} - {b}: median {d.median():+.2f}, {int((d>0).sum())}/{len(d)} up, Wilcoxon p={stats.wilcoxon(d).pvalue:.3g}")

print("\n[3] Does CI track muscle? within participant-session window-level Spearman r(CI, 70-110 Hz) and r(CI, 30-45 Hz), all task windows:")
r_hf = clean.groupby(["participant", "lab"]).apply(lambda g: stats.spearmanr(g.CI, g.hf)[0])
r_emg = clean.groupby(["participant", "lab"]).apply(lambda g: stats.spearmanr(g.CI, g.zemg)[0])
print(f"   r(CI, HF 70-110): median {r_hf.median():+.2f}  IQR [{r_hf.quantile(.25):+.2f}, {r_hf.quantile(.75):+.2f}]")
print(f"   r(CI, EMG 30-45): median {r_emg.median():+.2f}  IQR [{r_emg.quantile(.25):+.2f}, {r_emg.quantile(.75):+.2f}]")


print("\n[4] Calibration transfer: calibrate on Lab1, test on Lab2 (different day). AUC n_back_hard vs n_back_easy in Lab2.")
feats = []
for ch in ("AF7", "AF8"):
    feats += [f"b20_{ch}", f"al_{ch}", f"th_{ch}"]
res = []
for pid, g in clean.groupby("participant"):
    g1, g2 = g[g.lab == "Lab1"], g[g.lab == "Lab2"]
    te = g2[g2.condition.isin(["n_back_easy", "n_back_hard"])]
    if te.condition.nunique() < 2: continue
    yte = (te.condition == "n_back_hard").astype(int)
    r = {"participant": pid, "CI_fixed": roc_auc_score(yte, te.CI)}
    # z-score features vs that session's rest
    def zf(gs):
        rest = gs[gs.condition == "relaxation_video"]
        return (gs[feats] - rest[feats].mean()) / rest[feats].std()
    for name, (neg, pos) in {"LR_rest_vs_nback2": ("relaxation_video", "n_back_hard"),
                             "LR_nback1_vs_nback2": ("n_back_easy", "n_back_hard")}.items():
        tr = g1[g1.condition.isin([neg, pos])]
        if tr.condition.nunique() < 2: continue
        Xtr = zf(g1).loc[tr.index]; ytr = (tr.condition == pos).astype(int)
        m = LogisticRegression(C=0.1, max_iter=1000).fit(Xtr, ytr)
        r[name] = roc_auc_score(yte, m.predict_proba(zf(g2).loc[te.index])[:, 1])
    # within-session (same day) upper bound: first half vs second half of blocks is not possible; use Lab2 train->Lab1 test symmetric
    res.append(r)
R = pd.DataFrame(res).set_index("participant")
for c in R.columns:
    v = R[c].dropna()
    print(f"   {c:22s} median AUC {v.median():.2f}  IQR [{v.quantile(.25):.2f}-{v.quantile(.75):.2f}]  >0.6 in {int((v>0.6).sum())}/{len(v)}  <0.4 in {int((v<0.4).sum())}/{len(v)}")

print("\n[5] Spec difficulty presets: thresholds = 25/50/75th pct of CI during a Lab1 FOCUS block (n_back_hard).")
print("    Fraction of Lab2 time above the Lab1 median-threshold, per condition (median over participants):")
fr = []
for pid, g in clean.groupby("participant"):
    g1, g2 = g[g.lab == "Lab1"], g[g.lab == "Lab2"]
    foc = g1[g1.condition == "n_back_hard"].CI
    if len(foc) < 60 or g2.empty: continue
    thr = foc.quantile(0.5)
    fr.append({c: (g2[g2.condition == c].CI > thr).mean() for c in ["relaxation_video", "n_back_easy", "n_back_hard", "stroop_hard"] if (g2.condition == c).any()})
print("   ", pd.DataFrame(fr).median().round(2).to_dict(), f"(n={len(fr)})")
