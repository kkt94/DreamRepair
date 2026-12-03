"""LaTeX tables for the camera-repair paper (paper/tables/*.tex) from the run logs, through the same readers as
tools/summarize_final.py (log/stale/*.log). Numbers are success rates in percent. Run from the repository root: python tools/paper_tables.py"""
import importlib.util, io, contextlib, os, math

spec = importlib.util.spec_from_file_location("sf", "tools/summarize_final.py"); sf = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(sf)  # also rewrites log/final_tables.md/json
rd, avg, F15, F12 = sf.rd, sf.avg, sf.F15, sf.F12
O = "paper/tables"; os.makedirs(O, exist_ok=True)
B = ["spatial", "object", "goal", "long"]
_hu = lambda v: v + math.copysign(1e-9, v) if v else v  # round exact halves up (format() rounds them to even)
p = lambda x: f"{_hu(100 * x):.1f}"
SHADE = r"\rowcolor{teal!6} "


def emph(vals, fmt=None, second=True):
    """format numbers; best bold, second underlined (ties share the mark); None -> --"""
    fmt = fmt or p; ok = sorted({round(v, 6) for v in vals if v is not None and v == v}, reverse=True)
    out = []
    for v in vals:
        if v is None or v != v: out.append("--"); continue
        t = fmt(v)
        if ok and round(v, 6) == ok[0]: t = r"\textbf{" + t + "}"
        elif second and len(ok) > 2 and round(v, 6) == ok[1]: t = r"\underline{" + t + "}"
        elif second and len(ok) == 2 and round(v, 6) == ok[1] and False: pass
        out.append(t)
    return out


def hold_fill(d):
    for k in ("noise", "freeze2", "blur", "fog", "glare", "lens", "swap"):
        if k not in d and "black" in d: d[k] = d["black"]
    for k in ("freeze", "delay3", "replay", "shift"):
        if k not in d and "black1" in d: d[k] = d["black1"]
    return d


def suite(logs, hold=False):
    d = rd(*logs); return hold_fill(d) if hold else d


VLAS = [  # name, no repair logs, ours logs, hold logs, extra rows
    ("VLA-Adapter", lambda b: [f"rule_NOADNS_{b}"] if b != "long" else ["rule_NS_long", "rule_REV_noadns_long"], lambda b: [f"rule_NOADV20_{b}_a", f"rule_NOADV20_{b}_b"] if b != "long" else ["rule_V20_long_a", "rule_V20_long_b"],
     lambda b: [f"rule_HOLDLF_noad_{b}_a", f"rule_HOLDLF_noad_{b}_b"]),
    ("OpenVLA-OFT", lambda b: [f"rule_OFTNS_{b}"], lambda b: [f"rule_OFTV20_{b}_a", f"rule_OFTV20_{b}_b"], lambda b: [f"rule_HOLDLF_oft_{b}_a", f"rule_HOLDLF_oft_{b}_b"]),
    (r"$\pi_{0.5}$", lambda b: [f"rule_PINS_{b}"], lambda b: [f"rule_PIV20_{b}_a", f"rule_PIV20_{b}_b"], lambda b: [f"rule_HOLDLF_pi_{b}_a", f"rule_HOLDLF_pi_{b}_b"]),
]
DATA = {}
for name, ns, ours, hold in VLAS:
    DATA[name] = {b: dict(none=suite(ns(b)), ours=suite(ours(b)), hold=suite(hold(b), True)) for b in B}
DATA["OpenVLA-OFT"]["plus"] = {b: suite([f"rule_OFTPLUS_{b}"]) for b in B}

# ---------------- main table
def fitcol(L):
    """shrink a single-column table to the column width"""
    return [x.replace(r"\begin{tabular}", r"\resizebox{\columnwidth}{!}{\begin{tabular}", 1) if x.startswith(r"\begin{tabular}") else (r"\end{tabular}}" if x == r"\end{tabular}" else x) for x in L]
L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.6pt}",
     r"\begin{tabular}{l cc @{\hspace{7pt}} cc @{\hspace{7pt}} cc @{\hspace{7pt}} cc @{\hspace{9pt}} c}", r"\toprule",
     r"& \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Object} & \multicolumn{2}{c}{Goal} & \multicolumn{2}{c}{Long} & All suites\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-10}",
     r"Policy & Clean & Failures & Clean & Failures & Clean & Failures & Clean & Failures & Failures\\", r"\midrule"]


def fails(ds):
    out = []
    for b in B:
        a, n = avg(ds[b], F15); out.append(a if n else None)
    return out + [sum(out) / len(out)]


for i, (name, *_ ) in enumerate(VLAS):
    D = DATA[name]
    R = [(name, {b: D[b]["none"] for b in B}, True, False)]
    R += [(r"\quad + hold last frame$^\ddagger$", {b: D[b]["hold"] for b in B}, False, False), (r"\quad + DreamRepair", {b: D[b]["ours"] for b in B}, True, True)]
    if name == "OpenVLA-OFT": R.append((r"OpenVLA-OFT+ (robust-trained), alone", D["plus"], True, False))
    FV = [fails(ds) for _, ds, _, _ in R]; ref = FV[0][-1]
    cols = list(zip(*FV)); E = [emph(list(c)) for c in cols]  # best bold, second underlined, per column within this policy
    for r, (lab, ds, clean, ours) in enumerate(R):
        cells = []
        for j, b in enumerate(B):
            c = ds[b].get("clean"); cells += [p(c) if (clean and c is not None) else "--", E[j][r]]
        last = E[-1][r] + (r"\,{\color{pos}\scriptsize(+" + f"{_hu(100 * (FV[r][-1] - ref)):.1f}" + ")}" if ours else "")
        if lab.startswith("OpenVLA-OFT+"): L.append(r"\cmidrule(lr){1-10}")
        L.append((SHADE if ours else "") + lab + " & " + " & ".join(cells) + " & " + last + r"\\")
    if i < len(VLAS) - 1: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{\textbf{Per suite: success rates (\%) on LIBERO.} Failures: mean over the 15 failure types of \cref{tab:failures}, 100 episodes per suite and failure (Long: 50), identical across methods. "
      r"Every VLA is used as released, without any fine-tuning. "
      r"$^\ddagger$Oracle detection: the faulty cameras are given, and each is replaced by its last good image (no world model); on clean episodes it is identical to the policy alone. Bold: best, underlined: second best among the methods for the same policy. "
      r"OpenVLA-OFT+ is fine-tuned on perturbed views~\cite{fei2025liberoplus}.}",
      r"\label{tab:suite}", r"\end{table*}"]
open(f"{O}/tab_main.tex", "w").write("\n".join(L) + "\n")

# ---------------- per-failure table (mean over the four suites)
GROUPS = [("Information lost", ["black", "black1", "noise", "freeze", "freeze2", "flicker", "transient"]), ("Stale frames", ["delay3", "replay"]),
          ("Degraded image", ["blur", "fog", "glare", "lens"]), ("Wrong geometry", ["shift", "swap"])]
NM = {"black": "Both cameras black", "black1": "Third-person black", "noise": "Sensor noise", "freeze": "Third-person frozen", "freeze2": "Both frozen",
      "flicker": "Flicker", "transient": "Black for 3 decisions", "delay3": "Third-person delayed", "replay": "Third-person replays", "blur": "Defocus blur",
      "fog": "Fog", "glare": "Glare", "lens": "Dirty lens", "shift": "Third-person shifted", "swap": "Cables swapped"}
mean4 = lambda name, arm, k: sum(DATA[name][b][arm].get(k, float("nan")) for b in B) / 4
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{l cc ccc cc}", r"\toprule",
     r"& \multicolumn{2}{c}{VLA-Adapter} & \multicolumn{3}{c}{OpenVLA-OFT} & \multicolumn{2}{c}{$\pi_{0.5}$}\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}", r"Failure & None & Ours & None & Hold$^\ddagger$ & Ours & None & Ours\\", r"\midrule"]
for g, ks in GROUPS:
    L.append(r"\multicolumn{8}{l}{\textit{" + g + r"}}\\")
    for k in ks:
        v = [mean4("VLA-Adapter", "none", k), mean4("VLA-Adapter", "ours", k), mean4("OpenVLA-OFT", "none", k), mean4("OpenVLA-OFT", "hold", k),
             mean4("OpenVLA-OFT", "ours", k), mean4(r"$\pi_{0.5}$", "none", k), mean4(r"$\pi_{0.5}$", "ours", k)]
        s = emph(v[0:2]) + emph(v[2:5]) + emph(v[5:7])  # per policy: best bold, second underlined
        L.append(r"\quad " + NM[k] + " & " + " & ".join(s) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Success rate (\%) per failure}, mean over the four LIBERO suites. $^\ddagger$Hold last frame with oracle detection. Bold: best per policy; underlined: second.}",
      r"\label{tab:perfail}", r"\end{table}"]
open(f"{O}/tab_perfail.tex", "w").write("\n".join(L) + "\n")

# ---------------- SimplerEnv
S = {"none": rd("simpler_NS_gr00t", tag="none"), "hold": rd("simpler_HOLDLF_gr00t_a", "simpler_HOLDLF_gr00t_b", tag="hold"), "ours": rd("simpler_V20f_gr00t_a", "simpler_V20f_gr00t_b", tag="auto")}
for k in F12:
    if k not in ("flicker", "transient") and k not in S["hold"]: S["hold"][k] = S["hold"]["black"]
SN = {"black": "Black", "noise": "Noise", "freeze": "Frozen", "delay3": "Delayed", "replay": "Replay", "blur": "Blur", "fog": "Fog", "glare": "Glare", "lens": "Lens",
      "shift": "Shift", "flicker": "Flicker", "transient": "Transient"}
L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.4pt}", r"\begin{tabular}{l c " + "c" * len(F12) + " c}", r"\toprule",
     r"GR00T N1.6 & Clean & " + " & ".join(SN[k] for k in F12) + r" & Mean\\", r"\midrule"]
ARMS = [("Policy alone", "none"), (r"+ hold last frame$^\ddagger$", "hold"), ("+ DreamRepair", "ours")]
EC = {k: emph([S[a_][k] for _, a_ in ARMS]) for k in F12}; EM = emph([avg(S[a_], F12)[0] for _, a_ in ARMS])
for r, (lab, arm) in enumerate(ARMS):
    d = S[arm]; c = d.get("clean")
    L.append((SHADE if arm == "ours" else "") + lab + " & " + (p(c) if c is not None else "--") + " & " + " & ".join(EC[k][r] for k in F12) + " & " + EM[r] + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{SimplerEnv (Google Robot visual matching, 135 episodes per cell).} One camera; the world model is trained for this domain (\cref{sec:exp:simpler}). $^\ddagger$Oracle detection. Bold: best; underlined: second.}",
      r"\label{tab:simpler}", r"\end{table*}"]
open(f"{O}/tab_simpler.tex", "w").write("\n".join(L) + "\n")

# ---------------- ablations
AB = [("nochain", "Self-rollout training (black, noise, frozen)", ["black", "noise", "freeze2"]), ("route0", "Camera re-routing (swapped)", ["swap"]), ("blank0", "Blank-frame skip (flicker)", ["flicker"]),
      ("photo0", "Photometric matching (fog)", ["fog"]), ("sharp0", "Sharpness signal (blur)", ["blur"])]
full = {("ad", b): rd(f"rule_NOADV20_{b}_a", f"rule_NOADV20_{b}_b") for b in ("spatial", "goal")} | {("oft", b): rd(f"rule_OFTV20_{b}_a", f"rule_OFTV20_{b}_b") for b in ("spatial", "goal")}
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
     r"& \multicolumn{2}{c}{VLA-Adapter} & \multicolumn{2}{c}{OpenVLA-OFT}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Removed (failures) & Spatial & Goal & Spatial & Goal\\", r"\midrule"]
for v, lab, ks in AB:
    cells = []
    for pre, tag in (("ad", "ABL20"), ("oft", "ABL20oft")):
        for b in ("spatial", "goal"):
            d = rd(f"rule_{tag}_{v}_{b}"); f = full[(pre, b)]
            w = sum(d[k] for k in ks) / len(ks); fu = sum(f[k] for k in ks) / len(ks)
            e = emph([w, fu], fmt=lambda x: f"{_hu(100 * x):.0f}"); cells.append(f"{e[0]} / {e[1]}")
    L.append(lab + " & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Ablations}: success (\%) without the component / full method, on the failures the component addresses (in parentheses; frozen = both cameras frozen); the higher of each pair in bold. Clean success is unchanged by every removal (within 4 points).}",
      r"\label{tab:ablation}", r"\end{table}"]
AB_ROWS = {lab: row for lab, row in ((r.split(" & ")[0], r) for r in L if " / " in r)}  # merged into the body ablation table at the end
print("tables written:", sorted(os.listdir(O)))

# ---------------- what the layer replaces (share of faulty views given the drawing; clean: share of good views)
import re as _re
def repl(pat):
    agg = {}
    for b in B:
        for h in "ab":
            try: t = open(f"log/stale/{pat % (b, h)}.log", errors="ignore").read()
            except OSError: continue
            for l in t.splitlines():
                m = _re.match(r"^([a-z0-9]+):auto: [0-9.]+.*distrusted bad (\d+)/(\d+), distrusted good (\d+)/(\d+)", l)
                if m:
                    a = agg.setdefault(m.group(1), [0, 0, 0, 0])
                    for i in range(4): a[i] += int(m.group(2 + i))
    return agg
RP = {"VLA-Adapter": repl("rule_NOADV20_%s_%s"), "OpenVLA-OFT": repl("rule_OFTV20_%s_%s"), r"$\pi_{0.5}$": repl("rule_PIV20_%s_%s")}
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l ccc}", r"\toprule",
     r"Faulty views given the drawing (\%) & VLA-Adapter & OFT & $\pi_{0.5}$\\", r"\midrule"]
for g, ks in GROUPS:
    L.append(r"\multicolumn{4}{l}{\textit{" + g + r"}}\\")
    for k in ks:
        L.append(r"\quad " + NM[k] + " & " + " & ".join(f"{_hu(100 * RP[n][k][0] / RP[n][k][1]):.1f}" for n in RP) + r"\\")
L.append(r"\midrule")
L.append(r"Good views given the drawing, clean (\%) & " + " & ".join(f"{_hu(100 * RP[n]['clean'][2] / RP[n]['clean'][3]):.1f}" for n in RP) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{What DreamRepair replaces}, over all decisions after the onset (four suites). The shares are set by the failure rather than the policy: the counts differ between policies (sensor noise: 13{,}678 of 15{,}736 views for OpenVLA-OFT, 14{,}445 of 16{,}626 for $\pi_{0.5}$), the shares nearly coincide.}",
      r"\label{tab:replace}", r"\end{table}"]
open(f"{O}/tab_replace.tex", "w").write("\n".join(L) + "\n")

# ---------------- latency breakdown
def lat(tag, arm):
    t = open(f"log/stale/rule_{tag}.log", errors="ignore").read()
    m = _re.search(r"^" + arm + r": .*decision latency ms mean (\d+) p50 \d+ p95 \d+ \(world-model wait (\d+), rule (\d+), VLA (\d+)\)", t, _re.M)
    return [int(x) for x in m.groups()]
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{l l cccc}", r"\toprule",
     r"Policy & Setting & Total & Drawing wait & Rule & Policy\\", r"\midrule"]
for name, tg in [("VLA-Adapter", "adapter"), ("OpenVLA-OFT", "oft")]:
    a = lat(f"TIME20_{tg}_serial", "clean:none"); s_ = lat(f"TIME20_{tg}_serial", "clean:auto"); p_ = lat(f"TIME20_{tg}_pipe", "clean:auto")
    L.append(f"{name} & policy alone & {a[0]} & {a[1]} & {a[2]} & {a[3]}" + r"\\")
    L.append(f" & + DreamRepair, sequential & {s_[0]} & {s_[1]} & {s_[2]} & {s_[3]}" + r"\\")
    L.append(r"\rowcolor{teal!6} " + f" & + DreamRepair, pipelined & \\textbf{{{p_[0]}}} & {p_[1]} & {p_[2]} & {p_[3]}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Decision latency (ms)} on one B200 GPU, clean LIBERO-Spatial, mean over decisions. Pipelined: the next drawing is computed while the robot executes the current commands.}",
      r"\label{tab:latency}", r"\end{table}"]
open(f"{O}/tab_latency.tex", "w").write("\n".join(L) + "\n")
print("extra tables written")

# ================= appendix tables =================
SN4 = {"spatial": "Spatial", "object": "Object", "goal": "Goal", "long": "Long"}
ORDER = ["clean"] + [k for _, ks in GROUPS for k in ks]
NMC = dict(NM, clean="Clean (no failure)")
f1 = lambda d, k: p(d[k]) if k in d else "--"


def full_table(name, label, cap):
    D = DATA[name]
    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3.2pt}", r"\begin{tabular}{l " + " ".join(["ccc"] * 4) + "}", r"\toprule",
         "& " + " & ".join(r"\multicolumn{3}{c}{" + SN4[b] + "}" for b in B) + r"\\", "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(4)),
         "Failure & " + " & ".join(["Alone & Hold & Ours"] * 4) + r"\\", r"\midrule"]
    for k in ORDER:
        cells = []
        for b in B:
            n_, h_, o_ = D[b]["none"], D[b]["hold"], D[b]["ours"]
            if k == "clean": cells += [f1(n_, k), f1(n_, k), f1(o_, k)]
            else: cells += emph([n_.get(k), h_.get(k), o_.get(k)])
        L.append(NMC[k] + " & " + " & ".join(cells) + r"\\")
        if k == "clean": L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{" + cap + "}", r"\label{" + label + "}", r"\end{table*}"]
    return "\n".join(L) + "\n"


CAPF = r"\textbf{%s: success (\%%) per suite and failure.} Alone: the policy as released; Hold: last good frame with oracle detection (on clean episodes identical to Alone); Ours: DreamRepair. 100 episodes per cell (Long: 50); the 95\%% Wilson interval of a cell is at most $\pm$10 points (Long: $\pm$14). Bold: best; underlined: second."
open(f"{O}/tab_full_oft.tex", "w").write(full_table("OpenVLA-OFT", "tab:full:oft", CAPF % "OpenVLA-OFT"))
open(f"{O}/tab_full_pi.tex", "w").write(full_table(r"$\pi_{0.5}$", "tab:full:pi", CAPF % r"$\pi_{0.5}$"))
open(f"{O}/tab_full_ad.tex", "w").write(full_table("VLA-Adapter", "tab:full:ad", CAPF % "VLA-Adapter"))

# OFT+ and adapted VLA-Adapter, per suite and failure
ADP = {b: suite([f"rule_V20_{b}_a", f"rule_V20_{b}_b"]) for b in B}
L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3.2pt}", r"\begin{tabular}{l cccc @{\hspace{10pt}} cccc @{\hspace{10pt}} cccc}", r"\toprule",
     r"& \multicolumn{4}{c}{OpenVLA-OFT+ (robust-trained), alone} & \multicolumn{4}{c}{VLA-Adapter, adapted to drawings, + DreamRepair} & \multicolumn{4}{c}{VLA-Adapter as released, + DreamRepair}\\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}", "Failure & " + " & ".join([" & ".join(SN4[b] for b in B)] * 3) + r"\\", r"\midrule"]
for k in ORDER:
    L.append(NMC[k] + " & " + " & ".join([f1(DATA["OpenVLA-OFT"]["plus"][b], k) for b in B] + [f1(ADP[b], k) for b in B] + [f1(DATA["VLA-Adapter"][b]["ours"], k) for b in B]) + r"\\")
    if k == "clean": L.append(r"\midrule")
L.append(r"\midrule")
MV = {b: emph([avg(DATA["OpenVLA-OFT"]["plus"][b], F15)[0], avg(ADP[b], F15)[0], avg(DATA["VLA-Adapter"][b]["ours"], F15)[0]]) for b in B}
L.append(r"Mean of failures & " + " & ".join([MV[b][0] for b in B] + [MV[b][1] for b in B] + [MV[b][2] for b in B]) + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{A robust-trained policy and an adapted policy} (success, \%). Left: OpenVLA-OFT+, fine-tuned on perturbed views~\cite{fei2025liberoplus}, without DreamRepair. Middle: VLA-Adapter fine-tuned so that its actions on drawings match its actions on real images (\cref{sec:suppl:adapt}), with DreamRepair. Right: VLA-Adapter as released, with DreamRepair (main paper). Long uses the released policy in both VLA-Adapter columns.}",
      r"\label{tab:suppl:plus}", r"\end{table*}"]
open(f"{O}/tab_suppl_plus.tex", "w").write("\n".join(L) + "\n")

# oracle detection with the world model (told) and full ablations, VLA-Adapter
AB2 = [("told", "Oracle detection (told)"), ("nochain", "No self-rollout training"), ("route0", "No re-routing"), ("rewind0", "No rewind"), ("sticky0", "No return count"),
       ("blank0", "No blank-frame skip"), ("photo0", "No photometric matching"), ("sharp0", "No sharpness signal")]
SG = ["spatial", "goal"]
PT3 = [("ABL20", ("rule_NOADV20_{}_a", "rule_NOADV20_{}_b")), ("ABL20oft", ("rule_OFTV20_{}_a", "rule_OFTV20_{}_b")), ("ABL20pi", ("rule_PIV20_{}_a", "rule_PIV20_{}_b"))]
L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l l cc cc cc}", r"\toprule",
     r"& & \multicolumn{2}{c}{VLA-Adapter} & \multicolumn{2}{c}{OpenVLA-OFT} & \multicolumn{2}{c}{$\pi_{0.5}$}\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"Variant & Arm & Spatial & Goal & Spatial & Goal & Spatial & Goal\\", r"\midrule"]
for v, lab in AB2:
    ds = {(t, b): rd(f"rule_{t}_{v}_{b}") for t, _ in PT3 for b in SG}; fu = {(t, b): rd(*(x.format(b) for x in fx)) for t, fx in PT3 for b in SG}
    ks = [k for k in ORDER if any(k in d for d in ds.values())]
    for i, k in enumerate(ks):
        c = [" / ".join(emph([ds[x][k], fu[x][k]], fmt=lambda y: f"{_hu(100 * y):.0f}")) if k in ds[x] and k in fu[x] else "--" for x in ((t, b) for t, _ in PT3 for b in SG)]
        L.append((lab if i == 0 else "") + " & " + NMC[k].replace("Clean (no failure)", "Clean") + " & " + " & ".join(c) + r"\\")
    L.append(r"\midrule" if v != AB2[-1][0] else "")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{All ablations, per suite and failure} (success \%, variant / full method, 100 episodes per cell; the higher in bold). Told: exactly the faulty views are replaced by the drawing at every decision. --: not run.}", r"\label{tab:suppl:abl}", r"\end{table*}"]
open(f"{O}/tab_suppl_abl.tex", "w").write("\n".join(L) + "\n")

# unseen task per failure
U = [("Alone", ["rule_OFTNS_object"]), ("W/o Obj.", ["rule_HOLDC_noobj_object_a", "rule_HOLDC_noobj_object_b"]),
     ("With Obj.", ["rule_HOLDC_ctl_object_a", "rule_HOLDC_ctl_object_b"]), ("Final", ["rule_OFTV20_object_a", "rule_OFTV20_object_b"])]
UD = [(lab, rd(*lg)) for lab, lg in U]
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cccc}", r"\toprule",
     "Failure & " + " & ".join(lab for lab, _ in UD) + r"\\", r"\midrule"]
for k in ORDER:
    L.append(NMC[k].replace("Clean (no failure)", "Clean") + " & " + " & ".join((f1(d, k) for _, d in UD) if k == "clean" else emph([d.get(k) for _, d in UD])) + r"\\")
    if k == "clean": L.append(r"\midrule")
L += [r"\midrule", "Mean of failures & " + " & ".join(emph([avg(d, F15)[0] for _, d in UD])) + r"\\", r"\bottomrule", r"\end{tabular}",
      r"\caption{\textbf{Unseen task, per failure} (OpenVLA-OFT on LIBERO-Object, success \%). W/o Obj.: world model trained without any Object demonstration; With Obj.: same training budget with Object; Final: our world model. Each uses thresholds measured on its own clean Object runs.}", r"\label{tab:suppl:unseen}", r"\end{table}"]
open(f"{O}/tab_suppl_unseen.tex", "w").write("\n".join(L) + "\n")
print("appendix tables written")

# ================= big main table: every failure as a column, all policies and both simulators =================
SH = {"black": "Black", "black1": r"Black$^{3}$", "noise": "Noise", "freeze": r"Frozen$^{3}$", "freeze2": "Frozen", "flicker": "Flicker", "transient": "Blackout",
      "delay3": r"Delay$^{3}$", "replay": r"Replay$^{3}$", "blur": "Blur", "fog": "Fog", "glare": "Glare", "lens": "Lens", "shift": r"Shift$^{3}$", "swap": "Swap"}
COLS = [k for _, ks in GROUPS for k in ks]
L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{1.95pt}", r"\renewcommand{\arraystretch}{1.0}",
     r"\begin{tabular}{l c ccccccc cc cccc cc c}", r"\toprule",
     r"& & \multicolumn{7}{c}{Information lost} & \multicolumn{2}{c}{Stale} & \multicolumn{4}{c}{Degraded image} & \multicolumn{2}{c}{Geometry} & \\",
     r"\cmidrule(lr){3-9}\cmidrule(lr){10-11}\cmidrule(lr){12-15}\cmidrule(lr){16-17}",
     r"Policy / repair & Clean & " + " & ".join(SH[k] for k in COLS) + r" & Mean\\", r"\midrule"]
LIB = []
for name, *_ in VLAS:
    D = DATA[name]
    rows = [(name, {b: D[b]["none"] for b in B}, False)]
    rows += [(r"\quad + hold last frame$^\ddagger$", {b: D[b]["hold"] for b in B}, False), (r"\quad + DreamRepair", {b: D[b]["ours"] for b in B}, True)]
    if name == "OpenVLA-OFT": rows.append((r"OpenVLA-OFT+ (robust-trained), alone", D["plus"], False))
    LIB.append(rows)
L.append(r"\multicolumn{18}{l}{\textit{LIBERO (Franka; mean over Spatial, Object, Goal and Long)}}\\")
for bi, rows in enumerate(LIB):
    vals = [[sum(ds[b].get(k, float("nan")) for b in B) / 4 for k in COLS] for _, ds, _ in rows]
    means = [sum(v) / len(v) for v in vals]
    E = [emph([vals[r][c] for r in range(len(rows))]) for c in range(len(COLS))]; EM = emph(means)
    for r, (lab, ds, ours) in enumerate(rows):
        cl = sum(ds[b].get("clean", float("nan")) for b in B) / 4
        cs = "--" if "hold" in lab else p(cl)
        delta = r"\,{\color{pos}\tiny(+" + f"{_hu(100 * (means[r] - means[0])):.1f}" + ")}" if ours else ""
        if lab.startswith("OpenVLA-OFT+"): L.append(r"\cmidrule(lr){1-18}")
        L.append((SHADE if ours else "") + lab + " & " + cs + " & " + " & ".join(E[c][r] for c in range(len(COLS))) + " & " + EM[r] + delta + r"\\")
    L.append(r"\midrule")
L.append(r"\multicolumn{18}{l}{\textit{SimplerEnv (Google Robot, visual matching; one camera)}}\\")
GR = [("GR00T N1.6", S["none"], False), (r"\quad + hold last frame$^\ddagger$", S["hold"], False), (r"\quad + DreamRepair", S["ours"], True)]
vals = [[d.get(k) if k in F12 else None for k in COLS] for _, d, _ in GR]; means = [avg(d, F12)[0] for _, d, _ in GR]
E = [emph([vals[r][c] for r in range(3)]) if COLS[c] in F12 else ["\\textperiodcentered"] * 3 for c in range(len(COLS))]; EM = emph(means)
for r, (lab, d, ours) in enumerate(GR):
    cs = "--" if "hold" in lab else p(d["clean"])
    delta = r"\,{\color{pos}\tiny(+" + f"{_hu(100 * (means[r] - means[0])):.1f}" + ")}" if ours else ""
    L.append((SHADE if ours else "") + lab + " & " + cs + " & " + " & ".join(E[c][r] for c in range(len(COLS))) + " & " + EM[r] + delta + r"\\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{\textbf{Success rates (\%) under fifteen camera failures, for four policies on two simulators.} Every policy is used as released. "
      r"LIBERO: mean over the four suites (100 episodes per suite and failure; Long: 50); SimplerEnv: 135 episodes per cell, with the twelve failures that apply to a single camera (\textperiodcentered: not applicable). "
      r"$^{3}$Third-person camera only; Blackout: both cameras black for three decisions, then correct. Mean: over the failures, excluding clean. "
      r"$^\ddagger$Oracle detection: the faulty cameras are given and each is replaced by its last good image (no world model); on clean episodes it equals the policy alone, and failures that make the same views faulty from the same decision give it identical inputs, hence one shared result. "
      r"OpenVLA-OFT+ is fine-tuned on perturbed views~\cite{fei2025liberoplus}. Bold: best, underlined: second best for the same policy. Per suite: Suppl.~\cref{tab:suite}; every cell: Suppl.~\cref{tab:full:oft,tab:full:pi,tab:full:ad}.}",
      r"\label{tab:main}", r"\end{table*}"]
open(f"{O}/tab_big.tex", "w").write("\n".join(L) + "\n")
print("big table written")

# ================= paired clean / fog analysis (appendix) =================
import random as _random, json
from math import comb as _comb
def _load(names):
    d = {}
    for n in names:
        q = f"log/stale/{n}.json"
        if os.path.exists(q): d.update(json.load(open(q)))
    return d
def _pfmt(q): return "$<$0.001" if q < 0.001 else f"{q:.3f}"
def _mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(_comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def _boot(a, o, R=4000):
    _random.seed(0); n = len(a); ds = sorted(sum(o[i] - a[i] for i in [_random.randrange(n) for _ in range(n)]) / n for _ in range(R))
    return ds[int(.025 * R)], ds[int(.975 * R)]
PV = [("VLA-Adapter", lambda b: [f"rule_NOADNS_{b}"] if b != "long" else ["rule_REV_noadns_long"], lambda b: [f"rule_NOADV20_{b}_a", f"rule_NOADV20_{b}_b"] if b != "long" else ["rule_V20_long_a", "rule_V20_long_b"]),
      ("OpenVLA-OFT", lambda b: [f"rule_OFTNS_{b}"], lambda b: [f"rule_OFTV20_{b}_a", f"rule_OFTV20_{b}_b"]),
      (r"$\pi_{0.5}$", lambda b: [f"rule_PINS_{b}"], lambda b: [f"rule_PIV20_{b}_a", f"rule_PIV20_{b}_b"])]
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{l l cc cc c}", r"\toprule",
     r"Arm & Policy & Alone & Ours & $n_{\text{alone only}}$ / $n_{\text{ours only}}$ & 95\% CI of $\Delta$ & $p$\\", r"\midrule"]
for arm in ("clean", "fog"):
    for nm, fa, fo in PV:
        A_, O_ = [], []
        for b in B:
            a_ = _load(fa(b)).get(f"{arm}:none"); o_ = _load(fo(b)).get(f"{arm}:auto")
            if a_ and o_ and len(a_) == len(o_): A_ += [int(x) for x in a_]; O_ += [int(x) for x in o_]
        bb = sum(1 for x, y in zip(A_, O_) if x and not y); cc = sum(1 for x, y in zip(A_, O_) if y and not x); lo, hi = _boot(A_, O_)
        L.append(f"{arm.capitalize()} & {nm} & {p(sum(A_) / len(A_))} & {p(sum(O_) / len(O_))} & {bb} / {cc} & [{100 * lo:+.1f}, {100 * hi:+.1f}] & {_pfmt(_mcn(bb, cc))}" + r"\\")
    L.append(r"\midrule" if arm == "clean" else "")
L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Paired comparison on identical episodes} (all four suites). $n$: episodes that only one method completes; CI: bootstrap over episodes; $p$: exact McNemar test. Success here is pooled over all episodes (Long has 50 per failure, the other suites 100), whereas \cref{tab:main} averages the four suites with equal weight.}",
      r"\label{tab:suppl:clean}", r"\end{table}"]
open(f"{O}/tab_suppl_clean.tex", "w").write("\n".join(fitcol(L)) + "\n")
print("paired table written")

# ================= additional experiments (OpenVLA-OFT, Spatial + Goal, same world model) =================
SG = ["spatial", "goal"]
def rv(tag, b): return rd(f"rule_REV_{tag}_{b}_a", f"rule_REV_{tag}_{b}_b", f"rule_REV_{tag}_{b}_c", f"rule_REV_{tag}_{b}")
def mean_sg(get, k):
    v = [get(b).get(k) for b in SG]
    return None if any(x is None for x in v) else sum(v) / 2
FULL_SG = {b: rd(f"rule_OFTV20_{b}_a", f"rule_OFTV20_{b}_b") for b in SG}; NONE_SG = {b: rd(f"rule_OFTNS_{b}") for b in SG}
SAME = [("Policy alone", lambda b: NONE_SG[b]), ("Always draw", lambda b: rv("always", b)), ("Cheap detector + same WM", lambda b: rv("simplev2", b)),
        (r"DreamRepair", lambda b: FULL_SG[b])]
if all(all(k in rv(t, b) for k in F15 + ["clean"]) for t in ("always", "simplev2") for b in SG):
    GV = {g: ks for g, ks in GROUPS}
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{l c cccc c}", r"\toprule",
         r"OpenVLA-OFT, same WM & Clean & Lost & Stale & Degr. & Geom. & Mean\\", r"\midrule"]
    vals = []
    for lab, get in SAME:
        row = [mean_sg(get, "clean")]
        for g, ks in GROUPS:
            xs = [mean_sg(get, k) for k in ks]; row.append(None if any(x is None for x in xs) else sum(xs) / len(xs))
        xs = [mean_sg(get, k) for k in F15]; row.append(None if any(x is None for x in xs) else sum(xs) / len(xs)); vals.append(row)
    E_ = [emph([vals[r][c] for r in range(len(SAME))]) for c in range(6)]
    for r, (lab, _) in enumerate(SAME):
        L.append((SHADE if lab == "DreamRepair" else "") + lab + " & " + " & ".join(E_[c][r] for c in range(6)) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Same world model, different decisions} (OpenVLA-OFT, mean of Spatial and Goal, success \%). Always draw: every view is replaced by the drawing at every decision. Cheap detector: a view is replaced when it is blank, unchanged since the previous decision, or less than half or more than three times as sharp as at the first decision, and trusted again as soon as it passes. Lost / Stale / Degr. / Geom.: failure groups of \cref{tab:main}.}",
          r"\label{tab:same}", r"\end{table}"]
    open(f"{O}/tab_same.tex", "w").write("\n".join(L) + "\n"); print("same-WM table written")

ABX = [("nom2", r"No moved-pixel signal (ii)", ["freeze", "freeze2", "delay3", "replay", "shift"]), ("nostill", r"No stillness signal (iii)", ["freeze", "freeze2", "delay3", "replay"]),
       ("flat", r"Depth-0 thresholds at every depth", ["black", "black1", "noise", "freeze2", "flicker", "transient"])]
if all(all(k in rv(t, b) for k in ks + ["clean"]) for t, _, ks in ABX for b in SG):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Goal}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Removed (OpenVLA-OFT) & Failures & Clean & Failures & Clean\\", r"\midrule"]
    for t, lab, ks in ABX:
        cells = []
        for b in SG:
            d = rv(t, b); f = FULL_SG[b]
            w = sum(d[k] for k in ks) / len(ks); fu = sum(f[k] for k in ks) / len(ks); e = emph([w, fu], fmt=lambda x: f"{_hu(100 * x):.0f}")
            ce = emph([d["clean"], f["clean"]], fmt=lambda x: f"{_hu(100 * x):.0f}")
            cells += [f"{e[0]} / {e[1]}", f"{ce[0]} / {ce[1]}"]
        L.append(lab + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Ablations of the remaining rule components} (OpenVLA-OFT; success \%, without / full). Failures: mean over the failures each component addresses (stale and frozen views for (ii) and (iii); long outages and intermittent failures for the depth-dependent thresholds).}",
          r"\label{tab:ablx}", r"\end{table}"]
    open(f"{O}/tab_ablx.tex", "w").write("\n".join(L) + "\n"); print("extra ablation table written")

# ================= threshold scale (appendix) =================
SCL = [("0.7", "scale0.7"), ("1.0 (ours)", None), (r"1.4, (i) only", "scalei1.4"), ("1.4", "scale1.4"), ("2.0", "scale2.0")]
SK = ["clean", "black1", "delay3", "blur", "fog", "glare"]
if all(rv(t, b) for _, t in SCL if t for b in SG):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{l cccccc c}", r"\toprule",
         r"Threshold scale & Clean & Black$^{3}$ & Delay$^{3}$ & Blur & Fog & Glare & Mean\\", r"\midrule"]
    vals = []
    for lab, t in SCL:
        get = (lambda b: FULL_SG[b]) if t is None else (lambda b, t=t: rv(t, b))
        row = [mean_sg(get, k) for k in SK]; row.append(sum(row) / len(row)); vals.append(row)
    E_ = [emph([vals[r][c] for r in range(len(SCL))]) for c in range(len(SK) + 1)]
    for r, (lab, _) in enumerate(SCL):
        L.append((SHADE if "ours" in lab else "") + lab + " & " + " & ".join(E_[c][r] for c in range(len(SK) + 1)) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Threshold scale} (OpenVLA-OFT, mean of Spatial and Goal, success \%). All difference thresholds are multiplied by the scale; ``(i) only'' scales the overall-difference threshold and keeps the moved-pixel threshold. Mean: over all columns, including Clean. Larger thresholds pass more readable degradations (fog, glare) but miss stale views (delay).}",
          r"\label{tab:suppl:scale}", r"\end{table}"]
    open(f"{O}/tab_suppl_scale.tex", "w").write("\n".join(L) + "\n"); print("scale table written")

# ================= stress tests (appendix; 50 episodes per suite) =================
def rv1(tag, b): return rd(f"rule_REV_{tag}_{b}")
def pair(tag, fail, b):
    d = {}
    for l in open(f"log/stale/rule_REV_{tag}_{b}.log", errors="ignore") if os.path.exists(f"log/stale/rule_REV_{tag}_{b}.log") else []:
        m = _re.match(r"^([a-z0-9]+):([a-z]+): ([0-9.]+)", l)
        if m: d[(m.group(1), m.group(2))] = float(m.group(3))
    return d.get((fail, "none")), d.get((fail, "auto"))
ST = [("Onset: decision 6", "onset6", ["black", "delay3", "freeze2"]), ("Onset: decision 12", "onset12", ["black", "delay3", "freeze2"]),
      ("Outage: 8 decisions", "dur8", ["black", "freeze2"]), ("Outage: 16 decisions", "dur16", ["black", "freeze2"]),
      ("Third-person delay", "delayN", ["delay1", "delay5", "delay8"]), (r"Exec.\ noise $\sigma{=}0.1$", "exec0.1", ["clean"]),
      (r"Exec.\ noise $\sigma{=}0.2$", "exec0.2", ["clean"])]
NMS = dict(NM, delay1="1 decision", delay5="5 decisions", delay8="8 decisions", clean="clean cameras")
ready_ = all(all(pair(t, f, b)[1] is not None for f in fs) for _, t, fs in ST for b in SG)
if ready_:
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{l l cc cc}", r"\toprule",
         r"& & \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Goal}\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Setting & Failure & Alone & Ours & Alone & Ours\\", r"\midrule"]
    for lab, t, fs in ST:
        for i, f in enumerate(fs):
            cells = []
            for b in SG:
                a_, o_ = pair(t, f, b); cells += emph([a_, o_])
            L.append((lab if i == 0 else "") + " & " + NMS[f] + " & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule" if t != ST[-1][1] else "")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Stress tests} (OpenVLA-OFT, 50 episodes per cell). Failures starting later in the task; outages that end after 8 or 16 decisions; other delays; and working cameras with Gaussian noise added to the commands the robot executes (the world model receives the commands the policy issued). Runs separate from \cref{tab:suppl:recov}, so identical conditions can differ by single-cell run-to-run variation.}",
          r"\label{tab:suppl:stress}", r"\end{table}"]
    open(f"{O}/tab_suppl_stress.tex", "w").write("\n".join(L) + "\n"); print("stress table written")

# ================= same-WM comparison across three policies =================
STALE = ["delay3", "replay"]
POL3 = [("OpenVLA-OFT", SG, {"none": lambda b: rd(f"rule_OFTNS_{b}"), "always": lambda b: rv("always", b), "simple": lambda b: rv("simplev2", b), "ours": lambda b: FULL_SG[b]}),
        ("VLA-Adapter", SG, {"none": lambda b: rd(f"rule_NOADNS_{b}"), "always": lambda b: rv("adalways", b), "simple": lambda b: rv("adsimple", b), "ours": lambda b: rd(f"rule_NOADV20_{b}_a", f"rule_NOADV20_{b}_b")}),
        (r"$\pi_{0.5}$", SG, {"none": lambda b: rd(f"rule_PINS_{b}"), "always": lambda b: rv("pialways", b), "simple": lambda b: rv("pisimple", b), "ours": lambda b: rd(f"rule_PIV20_{b}_a", f"rule_PIV20_{b}_b")})]
def _stat(get, suites, keys):
    xs = [get(b).get(k) for b in suites for k in keys]
    return None if any(x is None for x in xs) else sum(xs) / len(xs)
if all(_stat(g, su, F15 + ["clean"]) is not None for _, su, gs in POL3 for g in gs.values()):
    MR = [("Policy alone", "none"), ("Always draw", "always"), ("Cheap detector", "simple"), ("DreamRepair", "ours")]
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}", r"\begin{tabular}{l ccc ccc ccc}", r"\toprule",
         r"& \multicolumn{3}{c}{OpenVLA-OFT} & \multicolumn{3}{c}{VLA-Adapter} & \multicolumn{3}{c}{$\pi_{0.5}$}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Same WM & Clean & Stale & Mean & Clean & Stale & Mean & Clean & Stale & Mean\\", r"\midrule"]
    cols = []
    for _, su, gs in POL3:
        for keys in (["clean"], STALE, F15):
            cols.append(emph([_stat(gs[m], su, keys) for _, m in MR]))
    for r, (lab, m) in enumerate(MR):
        L.append((SHADE if m == "ours" else "") + lab + " & " + " & ".join(c[r] for c in cols) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Same world model, different decisions}, three policies (success \%; mean of Spatial and Goal). Always draw: every view replaced at every decision. Cheap detector: a view is replaced when blank, unchanged since the previous decision, or less than half or more than three times as sharp as at the first decision, and trusted again as soon as it passes. Stale: delayed and replayed streams; Mean: the 15 failures. Per failure group for OpenVLA-OFT: Suppl.~\cref{tab:same}.}",
          r"\label{tab:same3}", r"\end{table}"]
    open(f"{O}/tab_same3.tex", "w").write("\n".join(L) + "\n"); print("3-policy same-WM table written")

# ================= recovery after an outage (appendix: return after the world model was wrong) =================
import re as _re
def _rec(tag, arm):
    p = f"log/stale/rule_{tag}.log"
    if not os.path.exists(p): return None
    for l in open(p, errors="ignore"):
        if l.startswith(arm + ":"):
            m = _re.search(r"return after outage: (\d+)/(\d+) episodes, decisions p50 ([\d-]+)", l); q = _re.search(r"after the outage (\d+)/(\d+)", l)
            if m and q: return float(l.split()[1]), int(m[1]), int(m[2]), int(m[3]), int(q[1]) / max(int(q[2]), 1)
    return None
RROWS = [("spatial", "Spatial"), ("goal", "Goal")]
if all(_rec(f"REV_recov_{n}_{b}", f"{f}:auto") for n in ("n0", "n0.1") for b, _ in RROWS for f in ("black", "freeze2")):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}", r"\begin{tabular}{ll l cc ccc}", r"\toprule",
         r"Suite & Outage & Thresholds & Alone & Ours & Returned & Decisions & Drawn after\\", r"\midrule"]
    for b, bn in RROWS:
        for f, fn in (("black", "black"), ("freeze2", "frozen")):
            for n, nn in (("n0", "--"), ("n0.1", r"$\sigma{=}0.1$")):
                r = _rec(f"REV_recov_{n}_{b}", f"{f}:auto"); a = rd(f"rule_REV_recov_{n}_{b}").get(f) if n == "n0.1" else None
                al = rd(f"rule_REV_recov_{n}_{b}", tag="none").get(f)
                L.append(f"{bn} & {fn}, noise {nn} & by depth & {'--' if al is None else f'{_hu(100 * al):.0f}'} & {_hu(100 * r[0]):.0f} & {r[1]}/{r[2]} & {r[3]} & {_hu(100 * r[4]):.0f}\\%" + r"\\")
            fl = _rec(f"REV_recov_flat_{b}", f"{f}:auto")
            if fl: L.append(f"{bn} & {fn}, noise -- & depth 0 & -- & {_hu(100 * fl[0]):.0f} & {fl[1]}/{fl[2]} & {fl[3]} & {_hu(100 * fl[4]):.0f}\\%" + r"\\")
        L.append(r"\midrule" if b == "spatial" else "")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Returning to the camera after an outage} (OpenVLA-OFT, 50 episodes). Both cameras are black or frozen for 8 decisions, then work again; noise: $\sigma{=}0.1$ on every executed command. Returned: episodes in which both real views are trusted again; Decisions: median decisions until then; Drawn after: share of working views still given the drawing. Depth 0: one-step thresholds at every depth.}",
          r"\label{tab:suppl:recov}", r"\end{table}"]
    open(f"{O}/tab_suppl_recov.tex", "w").write("\n".join(fitcol(L)) + "\n"); print("recovery table written")

# ================= self-rollout vs. the same extra training on clean data (appendix) =================
SRK = ["black", "noise", "freeze2"]
SRR = [("OpenVLA-OFT", "spatial", "ABL20oft_nochain_spatial", "REV_selfctl_oft_spatial", lambda: full[("oft", "spatial")]),
       ("OpenVLA-OFT", "goal", "ABL20oft_nochain_goal", "REV_selfctl_oft_goal", lambda: full[("oft", "goal")]),
       ("VLA-Adapter", "spatial", "ABL20_nochain_spatial", "REV_selfctl_ad_spatial", lambda: full[("ad", "spatial")]),
       ("VLA-Adapter", "goal", "ABL20_nochain_goal", "REV_selfctl_ad_goal", lambda: full[("ad", "goal")])]
if all(all(k in rd(f"rule_{c}") for k in SRK) for _, _, _, c, _ in SRR):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l l ccc}", r"\toprule",
         r"Policy & Suite & Before & + clean data & + self-rollout\\", r"\midrule"]
    for pol, s, a, c, f in SRR:
        vals = [sum(d[k] for k in SRK) / len(SRK) for d in (rd(f"rule_{a}"), rd(f"rule_{c}"), f())]
        e = emph(vals, fmt=lambda x: f"{_hu(100 * x):.1f}")
        L.append(f"{pol} & {s.capitalize()} & " + " & ".join(e) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Where the self-rollout gain comes from} (success \%, mean of both black, noise and both frozen, which run on drawings). + clean data: the same training budget on the original clean data instead of self-rollouts.}",
          r"\label{tab:suppl:selfroll}", r"\end{table}"]
    open(f"{O}/tab_suppl_selfroll.tex", "w").write("\n".join(L) + "\n"); print("self-rollout control table written")

# ================= Long: same world model, different decisions (appendix) =================
F15 = ["black", "black1", "noise", "freeze", "freeze2", "flicker", "transient", "delay3", "replay", "blur", "fog", "glare", "lens", "shift", "swap"]
SL = [("OpenVLA-OFT", ["rule_OFTNS_long"], ["rule_REV_always_long_a", "rule_REV_always_long_b"], ["rule_REV_simplev2_long_a", "rule_REV_simplev2_long_b"], ["rule_OFTV20_long_a", "rule_OFTV20_long_b"]),
      ("VLA-Adapter", ["rule_NS_long", "rule_REV_noadns_long"], ["rule_REV_adalways_long_a", "rule_REV_adalways_long_b"], ["rule_REV_adsimple_long_a", "rule_REV_adsimple_long_b"], ["rule_V20_long_a", "rule_V20_long_b"])]
def _m(names):
    d = {}
    for n in names: d.update({k: v for k, v in rd(n).items() if not k.startswith("_")})
    return d
_sl = [(p, [_m(x) for x in cols]) for p, *cols in SL]
if all(all(all(k in d for k in F15 + ["clean"]) for d in ds) for _, ds in _sl):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{OpenVLA-OFT} & \multicolumn{2}{c}{VLA-Adapter}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"LIBERO-Long & Clean & Failures & Clean & Failures\\", r"\midrule"]
    labs = ["Policy alone", "Always draw", "Cheap detector", "DreamRepair"]
    cols = []
    for _, ds in _sl:
        cols.append(emph([100 * d["clean"] for d in ds], fmt=lambda x: f"{_hu(x):.0f}")); cols.append(emph([100 * sum(d[k] for k in F15) / 15 for d in ds], fmt=lambda x: f"{_hu(x):.1f}"))
    for r, lab in enumerate(labs): L.append((SHADE if lab == "DreamRepair" else "") + lab + " & " + " & ".join(c[r] for c in cols) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Same world model on LIBERO-Long} (success \%, 50 episodes per cell; Failures: mean of the 15 failures). The detectors are those of \cref{tab:same3}.}",
          r"\label{tab:suppl:samelong}", r"\end{table}"]
    open(f"{O}/tab_suppl_samelong.tex", "w").write("\n".join(L) + "\n"); print("Long same-WM table written")

# ================= failures under execution noise (appendix) =================
def _pair2(names):
    d = {}
    for n in names:
        p = f"log/stale/rule_{n}.log"
        if not os.path.exists(p): continue
        for l in open(p, errors="ignore"):
            m = _re.match(r"^([a-z0-9]+):([a-z]+): ([0-9.]+)", l)
            if m: d[(m.group(1), m.group(2))] = float(m.group(3))
    return d
EF = {"Spatial": _pair2(["REV_execfail0.1_spatial", "REV_execfail0.1_spatial_c"]), "Goal": _pair2(["REV_execfail0.1_goal"])}
EFK = [("delay3", "Delayed"), ("black", "Both black"), ("freeze2", "Both frozen")]
if all(all((k, r) in d for k, _ in EFK for r in ("none", "auto")) for d in EF.values()):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Goal}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Failure, noisy execution & Alone & Ours & Alone & Ours\\", r"\midrule"]
    for k, lab in EFK:
        cells = []
        for s in ("Spatial", "Goal"):
            e = emph([100 * EF[s][(k, "none")], 100 * EF[s][(k, "auto")]], fmt=lambda x: f"{_hu(x):.0f}"); cells += e
        L.append(lab + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Camera failures while the robot does not move as commanded} (OpenVLA-OFT, 50 episodes per cell). Gaussian noise ($\sigma{=}0.1$) is added to every executed command, so the drawing follows the commanded rather than the executed motion; the failure starts at decision 2 and lasts to the end.}",
          r"\label{tab:suppl:execfail}", r"\end{table}"]
    open(f"{O}/tab_suppl_execfail.tex", "w").write("\n".join(L) + "\n"); print("exec+failure table written")

# ================= second seed (appendix; run-to-run variation) =================
SEEDR = [("OpenVLA-OFT", s, [f"rule_OFTV20_{s}_a", f"rule_OFTV20_{s}_b"], [f"rule_OFTV20s1_{s}_a", f"rule_OFTV20s1_{s}_b"]) for s in ("spatial", "object", "goal", "long")] + \
        [("VLA-Adapter", s, [f"rule_NOADV20_{s}_a", f"rule_NOADV20_{s}_b"], [f"rule_NOADV20s1_{s}_a", f"rule_NOADV20s1_{s}_b"]) for s in ("spatial", "object", "goal")] + \
        [(r"$\pi_{0.5}$", s, [f"rule_PIV20_{s}_a", f"rule_PIV20_{s}_b"], [f"rule_PIV20s1_{s}_a", f"rule_PIV20s1_{s}_b"]) for s in ("spatial", "goal")]
_sd = [(p, s, _m(a), _m(b)) for p, s, a, b in SEEDR]
if all(all(k in d for k in F15 + ["clean"]) for _, _, x, y in _sd for d in (x, y)):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l l cc cc c}", r"\toprule",
         r"& & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{Failures} & Largest\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Policy & Suite & seed 0 & seed 1 & seed 0 & seed 1 & cell gap\\", r"\midrule"]
    for p, s, x, y in _sd:
        L.append(f"{p} & {s.capitalize()} & {_hu(100 * x['clean']):.0f} & {_hu(100 * y['clean']):.0f} & {_hu(100 * sum(x[k] for k in F15) / 15):.1f} & {_hu(100 * sum(y[k] for k in F15) / 15):.1f} & {_hu(100 * max(abs(x[k] - y[k]) for k in F15)):.0f}" + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{A second seed} of DreamRepair (success \%; new failure realizations and world-model samples, same initial states). Largest cell gap: over single failures.}",
          r"\label{tab:suppl:seed}", r"\end{table}"]
    open(f"{O}/tab_suppl_seed.tex", "w").write("\n".join(L) + "\n"); print("seed table written")

# ================= harder conditions, compact (body) =================
def _pv(tag, f, r):
    d = _pair2([tag]); return d.get((f, r))
HROWS = [("Onset at decision 6", "REV_onset6_{s}", ["black", "delay3", "freeze2"]), ("Onset at decision 12", "REV_onset12_{s}", ["black", "delay3", "freeze2"]),
         ("Outage of 8 decisions", "REV_dur8_{s}", ["black", "freeze2"]), ("Outage of 16 decisions", "REV_dur16_{s}", ["black", "freeze2"]),
         ("Delay of 1 / 5 / 8 decisions", "REV_delayN_{s}", ["delay1", "delay5", "delay8"]),
         ("Noisy execution, working cameras", "REV_exec0.1_{s}", ["clean"]),
         ("Noisy execution + failure", "EXECFAIL", ["delay3", "black", "freeze2"]),
         ("Noisy execution + 8-decision outage", "REV_recov_n0.1_{s}", ["black", "freeze2"])]
def _hcell(tag, s, ks, r):
    if tag == "EXECFAIL":
        d = EF["Spatial" if s == "spatial" else "Goal"]; v = [d.get((k, r)) for k in ks]
    else:
        v = [_pv(tag.format(s=s), k, r) for k in ks]
    return None if any(x is None for x in v) else 100 * sum(v) / len(v)
_hv = [[_hcell(t, s, ks, r) for s in ("spatial", "goal") for r in ("none", "auto")] for _, t, ks in HROWS]
# failures never used while designing the rule, 100 episodes per cell
HELD = [("Upside-down third-person", "flip180"), ("Third-person rotated 10\\textdegree", "rot10"), ("Packet loss, both views", "packet"), ("Frame tearing, third-person", "tear")]
_held = [[_pv(f"HELD20oft_{s}", k, r) for s in ("spatial", "goal") for r in ("none", "auto")] for _, k in HELD]
_held = [[100 * x for x in row] for row in _held] if all(x is not None for row in _held for x in row) else None
if all(x is not None for row in _hv for x in row):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Goal}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Condition (OpenVLA-OFT) & Alone & Ours & Alone & Ours\\", r"\midrule"]
    for (lab, _, _), row in zip(HROWS, _hv):
        e = emph(row[0:2], fmt=lambda x: f"{_hu(x):.0f}") + emph(row[2:4], fmt=lambda x: f"{_hu(x):.0f}")
        L.append(lab + " & " + " & ".join(e) + r"\\")
    if _held:
        L += [r"\midrule", r"\multicolumn{5}{l}{\textit{Failures not used in designing the rule}}\\"]
        for (lab, _), row in zip(HELD, _held):
            e = emph(row[0:2], fmt=lambda x: f"{_hu(x):.0f}") + emph(row[2:4], fmt=lambda x: f"{_hu(x):.0f}")
            L.append(r"\quad " + lab + " & " + " & ".join(e) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Harder conditions} (success \%, 50 episodes per cell; mean of black, delayed and both frozen, outages: black and both frozen). Noisy execution: Gaussian noise ($\sigma{=}0.1$) on every executed command, which the drawing does not see. Bottom: failures never used in designing the rule, 100 episodes per cell. Per failure: Suppl.~\cref{tab:suppl:stress,tab:suppl:execfail,tab:suppl:recov}.}",
          r"\label{tab:hard}", r"\end{table}"]
    open(f"{O}/tab_hard.tex", "w").write("\n".join(L) + "\n"); print("harder-conditions table written")

# ================= severity and wrist-side stale streams (appendix; OpenVLA-OFT, 100 episodes per cell) =================
_MAIN = {b: (rd(f"rule_OFTNS_{b}"), rd(f"rule_OFTV20_{b}_a", f"rule_OFTV20_{b}_b")) for b in ("spatial", "goal")}
SEVR = [(r"\textit{Sensor noise}", None), (r"\quad image replaced by noise (main)", ("main", "noise")), (r"\quad added, $\sigma{=}40$", ("SEV", "noise40")), (r"\quad added, $\sigma{=}20$", ("SEV", "noise20")),
        (r"\textit{Defocus blur}", None), (r"\quad $\sigma{=}9$ (main)", ("main", "blur")), (r"\quad $\sigma{=}5$", ("SEV", "blur5")), (r"\quad $\sigma{=}3$", ("SEV", "blur3")),
        (r"\textit{Stale streams, 3 decisions}", None), (r"\quad third-person delayed (main)", ("main", "delay3")), (r"\quad wrist delayed", ("SEV", "delay3w")),
        (r"\quad third-person replays (main)", ("main", "replay")), (r"\quad wrist replays", ("SEV", "replayw"))]
def _sev(src, k, b):
    if src == "main": return [_MAIN[b][0].get(k), _MAIN[b][1].get(k)]
    return [_pv(f"SEV20oft_{b}", k, r) for r in ("none", "auto")]
_sv = {lab: [x for b in ("spatial", "goal") for x in _sev(*sk, b)] for lab, sk in SEVR if sk}
if all(x is not None for v in _sv.values() for x in v):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l cc cc}", r"\toprule",
         r"& \multicolumn{2}{c}{Spatial} & \multicolumn{2}{c}{Goal}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Failure (OpenVLA-OFT) & Alone & Ours & Alone & Ours\\", r"\midrule"]
    for lab, sk in SEVR:
        if not sk: L.append(r"\multicolumn{5}{l}{" + lab + r"}\\"); continue
        v = [100 * x for x in _sv[lab]]
        L.append(lab + " & " + " & ".join(emph(v[0:2], fmt=lambda x: f"{_hu(x):.0f}") + emph(v[2:4], fmt=lambda x: f"{_hu(x):.0f}")) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Severity and wrist-side stale streams} (OpenVLA-OFT, success \%, 100 episodes per cell; the higher of each pair in bold). (main): the failure of the main protocol. Added noise and blur are applied to both views; the wrist rows fail only the wrist camera, where the moved-pixel signal does not apply.}",
          r"\label{tab:suppl:sev}", r"\end{table}"]
    open(f"{O}/tab_suppl_sev.tex", "w").write("\n".join(L) + "\n"); print("severity table written")

# ================= body ablation table: every component of the method, three policies, mean of Spatial and Goal on the failures it targets =================
POL3 = [("ad", "ABL20"), ("oft", "ABL20oft"), ("pi", "ABL20pi")]
full[("pi", "spatial")], full[("pi", "goal")] = (rd(f"rule_PIV20_{b}_a", f"rule_PIV20_{b}_b") for b in SG)
def _m(d, ks): return sum(d[k] for k in ks) / len(ks)
def _cell(pairs):
    """pairs: (without, full) per suite, or None -> --; shows the mean over the suites"""
    if pairs is None: return "--"
    e = emph([sum(a for a, _ in pairs) / len(pairs), sum(f for _, f in pairs) / len(pairs)], fmt=lambda x: f"{_hu(100 * x):.0f}"); return f"{e[0]} / {e[1]}"
def _abl(tag, ks): return {pre: [(_m(rd(f"rule_{t}_{tag}_{b}"), ks), _m(full[(pre, b)], ks)) for b in SG] for pre, t in POL3}
def _row(lab, by): return r"\quad " + lab + " & " + " & ".join(_cell(by.get(pre)) for pre, _ in POL3) + r"\\"
SRK2 = ["black", "noise", "freeze2"]
ctl = {(p_, b): rd(f"rule_REV_selfctl_{p_}_{b}") for p_ in ("ad", "oft") for b in SG}
_oft = lambda t, ks: {"oft": [(_m(rv(t, b), ks), _m(FULL_SG[b], ks)) for b in SG]}
if all(all(k in ctl[x] for k in SRK2) for x in ctl) and all(all(k in rv(t, b) for k in ks) for t, _, ks in ABX for b in SG):
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}l ccc@{}}", r"\toprule",
         r"Removed (failures) & VLA-Adapter & OFT & $\pi_{0.5}$\\", r"\midrule", r"\multicolumn{4}{l}{\textit{World model}}\\",
         _row("Self-rollout training (black, noise, frozen)", _abl("nochain", SRK2)),
         _row(r"$\hookrightarrow$ same budget on clean data", {p_: [(_m(ctl[(p_, b)], SRK2), _m(full[(p_, b)], SRK2)) for b in SG] for p_ in ("ad", "oft")}),
         r"\multicolumn{4}{l}{\textit{Signals}}\\",
         _row("Moved-pixel (ii) (stale, frozen, shifted)", _oft("nom2", ABX[0][2])),
         _row("Stillness (iii) (stale, frozen)", _oft("nostill", ABX[1][2])),
         _row("Sharpness (iv) (blur)", _abl("sharp0", ["blur"])),
         _row("Photometric matching (fog)", _abl("photo0", ["fog"])),
         r"\multicolumn{4}{l}{\textit{Rule}}\\",
         _row("Blank-frame skip (flicker)", _abl("blank0", ["flicker"])),
         _row("Camera re-routing (swapped)", _abl("route0", ["swap"])),
         _row(r"Rewind (frozen$^{3}$, delayed, replayed)", _abl("rewind0", ["freeze", "delay3", "replay"])),
         _row("Return count (intermittent, delayed, replayed)", _abl("sticky0", ["flicker", "transient", "replay", "delay3"]))]
    L += [r"\bottomrule", r"\end{tabular}", r"\caption{\textbf{Ablations}: success (\%) without the component / full method, mean of Spatial and Goal on the failures it addresses (in parentheses); higher in bold. $\hookrightarrow$: same training budget on clean data. --: not run. Per suite: Suppl.~\cref{tab:suppl:abl,tab:ablx}.}",
          r"\label{tab:ablation}", r"\end{table}"]
    open(f"{O}/tab_ablation.tex", "w").write("\n".join(L) + "\n"); print("merged ablation table written")
