"""
Intent-tracking feedback with a learned forward model (v2b). Same detector/compensator as intent_feedback.py, but the
intended motion comes from a small MLP fit on the training demonstrations that also sees the arm's joint positions
(robot proprioception, available on a real robot too): commands of this and the 3 previous steps, eef orientation,
position, gripper opening, sin/cos of the 7 joints -> next-step eef translation (3) and rotation vector (3).

    fit:   python intent_mlp.py fit --dataset libero_spatial_no_noops --out ../evals/calibration/intent_mlp_spatial
           (writes <out>.pt and <out>.json; held-out demos give the null distributions of both statistics)
           several datasets of the same robot/controller, plus the joint OOD gate (<out>_ood.json):
           python intent_mlp.py fit --dataset libero_spatial_no_noops,libero_object_no_noops,libero_goal_no_noops,libero_10_no_noops \
               --out ../evals/calibration/intent_mlp_libero4 --ood
    ablation variants (field "ablation" in the calibration json; absent = the method as published, unchanged):
           python intent_mlp.py ablate --base ../evals/calibration/intent_mlp_spatial_ood.json --ablation identity_model \
               --out ../evals/calibration/intent_mlp_spatial_ood_abl_identity_model.json
      always_on      no statistical gate: k = online estimate (clipped) whenever sxx >= sxx_min, rate term every step
      identity_model forward model = realization_gain * commanded offset; sxx_min/k band/dead band refit on held-out demos
      rate_only      k fixed to 1 (no gain compensation, e integrates exp - realized); dead band refit with k = 1
      gain_only      no rate term (gain statistic and band unchanged)
    threshold-free decision (field "decision": "relative" in the calibration json; absent = the method above, unchanged):
           python intent_mlp.py relative --base ../evals/calibration/intent_mlp_spatial_ood.json \
               --out ../evals/calibration/intent_mlp_spatial_rel.json
      Same forward model, statistics and compensation law (command / k, + e / W / (k * realization_gain)), but no
      training-demo threshold: every gate compares two predictors' one-step-ahead squared errors on the realized motion,
      leaky over the window W (per group T / R):
        gain   k-scaled model vs the model as is   -> divide by k while the k-scaled model predicted better
        rate   model + drift term vs model alone   -> cancel e / W while adding the drift term predicted better
        trust  forward model vs the model-free baseline "motion ~ the policy's commanded OSC offset", each with its own
               scale and offset over the window (so the gain / drift that k and e correct counts for neither) -> while
               the baseline explains the motion better in either group: no correction and statistics frozen (replaces
               the joint OOD gate; distrust needs evidence against the model, a correction needs evidence for it)
      W = the policy's executed action chunk (8 actions per query in LIBERO for VLA-Adapter and OpenVLA-OFT), used as
      the time constant of k, e and every error accumulator (instead of 24 / 8). Remaining constants from the base json:
      k_clip (sign / order-of-magnitude bound of the gain, not fitted) and realization_gain (compensation scale, as v2).
    proportional variant ("decision": "relative_prop"; writer: relative ... --decision relative_prop): the same
      comparisons, but each correction is applied in proportion to the fraction of the window's prediction error it
      removes (gain k_eff = 1 + (k - 1) w_k, drift term x w_e, whole correction x w_t; see _correct_prop), so a
      marginal, noise-level advantage gives a near-zero correction instead of a full one.
    resolution-gated variant ("decision": "relative_res"; writer: relative ... --decision relative_res): as "relative",
      but a term acts only if the error it removes exceeds what the forward model itself currently explains beyond the
      policy's raw command (see _correct_res); near-silent on nominal arms, unchanged reaction to robot-init drift.
    "relative_res2": relative_res, with the gain judged one chunk ahead and both terms required to beat a fit of the
      residual on the policy's command change (see _correct_res2): immune to reversing / stop-go command patterns.
    "relative_res3": relative_res2 acting only from the policy's first own command on (warm-up steps observed, not
      corrected; see _correct_res3).
    "relative_res2_wus": relative_res2 with the warm-up forward model before the policy's first own command and the
      demo model after it (cal keys "model" and "model_warmup"; see _correct_res2_wus).
    "relative_res2_wur": relative_res2_wus with all statistics restarted at the model switch (see _correct_res2_wur).
    "relative_res2_wrc": relative_res2_wus with the statistics recomputed at the switch from the last W warm-up steps
      under the demo model (see _correct_res2_wrc).
    "relative_res2_wrd": relative_res2_wur plus the displacement still to be undone at the switch, relative to the
      settled pose a remaining-settling model predicted at the reset (cal key "model_settle"; see _correct_res2_wrd).
    "relative_res2_wst": relative_res2 with one forward model (the demo model) throughout; at the policy's first own command
      the statistics restart and the displacement since the first observation (the commanded-still warm-up) is undone.
    "relative_res2_wfo": relative_res2_wrd whose remaining displacement is measured from the arm's first observation
      (no settling model).
    "relative_wrd": the warm-up handling of relative_res2_wrd (warm-up model before the policy's first own command,
      statistics restarted and the remaining displacement undone at it) with the "relative" decision throughout.
"""

import collections
import json
import os
import sys

import numpy as np

GROUPS = (("T", slice(0, 3), 0.05), ("R", slice(3, 6), 0.5))


def features(cmd7, lags, R, pos, grip, joints):
    """cmd7 = [0.05 * a[:3], 0.5 * a[3:6], a[6]]; lags = 3 previous cmd7; R = 3x3 eef orientation."""
    return np.concatenate([cmd7, *lags, R.ravel(), pos, grip, np.sin(joints), np.cos(joints)])


def cmd_of(a):
    a = np.asarray(a, dtype=np.float64)
    return np.r_[0.05 * a[:3], 0.5 * a[3:6], a[6]]


class Model:
    def __init__(self, path):
        import torch
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.net = make_net(blob["d_in"]); self.net.load_state_dict(blob["state"]); self.net.eval()
        self.mu, self.sd, self.ysd = blob["mu"], blob["sd"], blob["ysd"]
        self.torch = torch

    def __call__(self, X):
        with self.torch.no_grad():
            X = np.atleast_2d(X)
            return self.net(self.torch.tensor((X - self.mu) / self.sd, dtype=self.torch.float32)).numpy() * self.ysd


def make_net(d_in):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(d_in, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(),
                               torch.nn.Linear(256, 6))


ABLATIONS = (None, "always_on", "identity_model", "rate_only", "gain_only")
DECISIONS = (None, "relative", "relative_prop", "relative_res", "relative_res2", "relative_res3", "relative_res2_wus", "relative_res2_wur", "relative_res2_wrc", "relative_res2_wpr", "relative_res2_wrd", "relative_wrd", "relative_res2_wst", "relative_res2_wfo")


class IdentityModel:
    """Ablation forward model without learning: the eef realizes the demo realization gain times the commanded OSC
    offset (features start with cmd7 = [0.05 * a[:3], 0.5 * a[3:6], gripper]), one gain per group (T, R)."""

    def __init__(self, gain_T, gain_R):
        self.g = np.r_[[gain_T] * 3, [gain_R] * 3]

    def __call__(self, X):
        return np.atleast_2d(X)[:, :6] * self.g


def _unexplained(s, key):
    """Leaky (time constant W) residual sum of squares of the realized motion y after the best scale and offset of the
    predictor `key` ("m": forward model, "c": the policy's commanded OSC offset) over the window. Both predictors get the same freedom
    (one scale, one 3-vector offset), so a gain change or a constant drift (what k and e correct) counts for neither;
    what remains is how well each one explains the motion's variation."""
    n = s["n"]
    if n <= 0:
        return 0.0
    cyy = s["yy"] - float(s["y"] @ s["y"]) / n
    cpp = s[key + key] - float(s[key] @ s[key]) / n
    cpy = s[key + "y"] - float(s[key] @ s["y"]) / n
    return cyy - (cpy * cpy / cpp if cpp > 1e-30 else 0.0)


class IntentFeedbackMLP:
    def __init__(self, cal, model_path):
        self.ablation = cal.get("ablation")   # absent -> None: the published method, code path unchanged
        assert self.ablation in ABLATIONS, f"unknown ablation {self.ablation!r}"
        self.decision = cal.get("decision")   # absent -> None: training-demo thresholds, code path unchanged
        assert self.decision in DECISIONS, f"unknown decision {self.decision!r}"
        assert self.decision is None or self.ablation is None, "relative decisions are not combined with ablations"
        if self.ablation == "identity_model":
            self.cal, self.model = cal, IdentityModel(cal["T"]["realization_gain"], cal["R"]["realization_gain"])
        else:
            self.cal, self.model = cal, Model(model_path)
        if self.decision in ("relative_res2_wus", "relative_res2_wur", "relative_res2_wrc", "relative_res2_wpr", "relative_res2_wrd", "relative_wrd", "relative_res2_wfo"):   # demo model (cal["model"]) + warm-up model (cal["model_warmup"])
            self.model_demo, self.model_warmup = self.model, Model(cal["model_warmup"])
        if self.decision in ("relative_res2_wrd", "relative_wrd"):   # remaining-settling model (tools/intent_mlp_warmup.py fit_settle)
            self.model_settle = Model(cal["model_settle"])
        self.reset()

    def reset(self):
        self.prev = None
        self.lags = [np.zeros(7)] * 3
        self.st = {g: {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0} for g, _, _ in GROUPS}
        self.exp = None
        self.fired = {"gain": 0, "rate": 0, "steps": 0, "gain_T": 0, "gain_R": 0, "rate_T": 0, "rate_R": 0}
        if self.decision in ("relative", "relative_prop", "relative_res", "relative_res2", "relative_res3", "relative_res2_wus", "relative_res2_wur", "relative_res2_wrc", "relative_res2_wpr", "relative_res2_wrd", "relative_wrd", "relative_res2_wst", "relative_res2_wfo"):
            # per group: gain / rate statistics (time constant W), the leaky one-step-ahead squared errors of the
            # competing predictors G1 / Gk (model as is / k-scaled) and R0 / R1 (without / with the drift term), and
            # the leaky moments of realized motion y, model prediction m and policy command c for the trust comparison
            self.rs = {g: {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                           "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                           "c": np.zeros(3), "cc": 0.0, "cy": 0.0} for g, _, _ in GROUPS}
            self.dec = None
        if self.decision in ("relative_res", "relative_res2", "relative_res3", "relative_res2_wus", "relative_res2_wur", "relative_res2_wrc", "relative_res2_wpr", "relative_res2_wrd", "relative_res2_wst", "relative_res2_wfo"):
            # model prediction for the policy's own commands (policy-command lags), i.e. as if never corrected
            for g in self.rs:
                self.rs[g].update(q=np.zeros(3), qq=0.0, qy=0.0)
            self.lags_pol = [np.zeros(7)] * 3
        if self.decision in ("relative_res2", "relative_res3", "relative_res2_wus", "relative_res2_wur", "relative_res2_wrc", "relative_res2_wpr", "relative_res2_wrd", "relative_res2_wst", "relative_res2_wfo"):
            self.cmd0, self.onset = None, False
            # test accumulators of the command-change explanation: residual (without the term) x policy command change
            for g in self.rs:
                self.rs[g].update(Gr=0.0, Gc=0.0, Rr=0.0, Rc=0.0)
            self.pol_prev = np.zeros(7)
            self.khist = collections.deque(maxlen=self.cal["window"] + 1)
            self.k_lag, self.dpol = None, np.zeros(7)
        if self.decision == "relative_res2_wrd":
            self.settled, self.undo, self.n_pre = None, None, 0
        if self.decision in ("relative_res2_wst", "relative_res2_wfo"):
            self.first, self.undo, self.n_pre = None, None, 0
        if self.decision == "relative_wrd":
            self.cmd0, self.onset = None, False
            self.settled, self.undo, self.n_pre = None, None, 0
        if self.decision in ("relative_res2_wrc", "relative_res2_wpr"):
            self.wbuf = collections.deque(maxlen=self.cal["window"]); self.wpend = None

    def _correct_res2(self, a, apply=True):
        """relative_res plus two guards against command-pattern changes of a nominal arm (hesitant, reversing,
        oscillating policies under unfamiliar views), no constants other than W:
          gain   judged one chunk ahead: the k-scaled model's error uses the k estimated W steps earlier. An actuation
                 gain change persists across chunks; the forward model's systematic over-prediction on a reversal or a
                 stop is tied to that command pattern and does not carry the next chunk's motion;
          both   the error a term removes must also exceed what a fit of the residual on the policy's latest command
                 change removes (same window), i.e. unexplained motion that is accounted for by the command change
                 itself is not evidence of drift or gain error. With a still, uncommanded arm (robot-init idle steps)
                 the command change is 0 and this explains nothing."""
        W = self.cal["window"]
        self.fired["steps"] += 1
        cmd_pol = cmd_of(a)
        trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
        dec = {}
        for g, sl, unit in GROUPS:
            c, s = self.cal[g], self.rs[g]
            k_raw = float(np.clip(s["sxy"] / s["sxx"], *c["k_clip"])) if s["sxx"] > 0 else 1.0
            res = self._resolution(s)
            tg = s["Gr"] ** 2 / s["Gc"] if s["Gc"] > 0 else 0.0
            tr = s["Rr"] ** 2 / s["Rc"] if s["Rc"] > 0 else 0.0
            k = k_raw if (s["G1"] - s["Gk"]) > max(res, tg) else 1.0
            rate_on = bool((s["R0"] - s["R1"]) > max(res, tr))
            if not apply:   # relative_res3 before the policy's first command: decide nothing, apply nothing
                k, rate_on = 1.0, False
            dec[g] = (k_raw, k, rate_on, s["e"].copy())
            if not trusted or not apply:
                continue
            if k != 1.0:
                a[sl] = a[sl] / k; self.fired["gain"] += 1; self.fired["gain_" + g] += 1
            if rate_on:
                a[sl] = a[sl] + s["e"] / W / (1.0 * c["realization_gain"] * unit); self.fired["rate"] += 1; self.fired["rate_" + g] += 1
            a[sl] = np.clip(a[sl], -1, 1)
        if not trusted and apply:
            self.fired["ood"] = self.fired.get("ood", 0) + 1
        R, pos, grip, joints = self.prev
        cmd = cmd_of(a)
        P = self.model(np.stack([features(cmd, self.lags, R.as_matrix(), pos, grip, joints),
                                 features(cmd_pol, self.lags_pol, R.as_matrix(), pos, grip, joints)]))
        self.exp, self.exp_pol = P[0], P[-1]
        self.khist.append({g: dec[g][0] for g in dec})
        self.k_lag = self.khist[0] if len(self.khist) == self.khist.maxlen else None   # k of W steps earlier
        self.dpol = cmd_pol - self.pol_prev; self.pol_prev = cmd_pol
        self.dec = (dec, trusted, cmd_pol)
        self.lags = [cmd] + self.lags[:2]
        self.lags_pol = [cmd_pol] + self.lags_pol[:2]
        return a

    def _correct_res2_wus(self, a):
        """relative_res2 with the forward model switched at the policy's first own command: before it (the evaluator's
        warm-up, which repeats one fixed hold command from the reset) the warm-up model (fit on demo transitions + the
        evaluator warm-up rebuilt from the training demos' own first states, tools/intent_mlp_warmup.py) predicts the
        motion, so the nominal arm's settling is explained and left alone while a robot-init drift (toward a different
        posture target) stays unexplained; from the first own command on, the demo model. The warm-up model is not used
        later because its inputs cannot tell a mid-task stop from a warm-up step (zero command, hold-command lags) and
        it then predicts a settling that does not occur (CPU: explained fraction at rest after the warm-up -9..-35 vs
        -0.4..-1.9 for the demo model; GPU Goal robot-init 70.7 -> 64.3, 126 corrections / episode). Onset = the first
        command that differs from the first command after reset, as relative_res3; no constant."""
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
        self.model = self.model_demo if self.onset else self.model_warmup
        return self._correct_res2(a)

    def _correct_res2_wur(self, a):
        """relative_res2_wus whose statistics restart when the forward model is switched (the policy's first own
        command). Every statistic (k, e, the error accumulators, the trust moments) is defined against the model's
        predictions; carried across the switch, the warm-up model's e (unexplained = actual minus the predicted
        return toward the nominal posture) keeps pushing after the arm has been brought back. CPU, exact LIBERO-Plus
        Goal robot-init warm-up + 40 demo commands: |e| at the switch 1.6 cm / 4.5 deg (old model 1.0 cm / 1.2 deg),
        the first 16 policy steps then get 7x the correction of relative_res2 and the rotation from the nominal path
        grows 1.4 -> 4.2 deg (relative_res2 stays at 3.1 deg); in the 79 episodes the warm-up model lost on GPU it grows
        1.2 -> 5.7 deg. Restarting leaves the warm-up's restored start state and lets the demo model re-estimate any
        drift that continues. No constant."""
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
        if self.onset and not was:
            for g in self.rs:
                self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                              "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                              "c": np.zeros(3), "cc": 0.0, "cy": 0.0, "q": np.zeros(3), "qq": 0.0, "qy": 0.0,
                              "Gr": 0.0, "Gc": 0.0, "Rr": 0.0, "Rc": 0.0}
            self.khist = collections.deque(maxlen=self.cal["window"] + 1)
            self.k_lag = None
        self.model = self.model_demo if self.onset else self.model_warmup
        return self._correct_res2(a)

    def _correct_res2_wrc(self, a):
        """relative_res2_wus whose statistics are RECOMPUTED at the model switch: the last W warm-up steps (stored
        states, executed and policy commands, applied gains) are replayed through the relative_res2 update with the
        demo model's predictions, from zero, exactly as if the demo model had been running. e then holds the motion the
        demo model does not explain in the recent window (the drift, still going at the switch), without the warm-up
        model's predicted return toward the nominal posture (which, carried over, double-counts; relative_res2_wus) and
        without being discarded (relative_res2_wur). The demo model is evaluated on the executed commands, which carry
        the warm-up corrections and lie within its data; for the hold command itself it predicts ~no motion. No
        constant: the window is W."""
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
        if self.onset and not was:
            self._recompute_with(self.model_demo)
            if self.decision == "relative_res2_wpr":   # + the nominal return the warm-up model still predicts from here
                R, pos, grip, joints = self.prev
                hold = self.cmd0 if self.cmd0 is not None else a
                r = self.model_warmup(features(cmd_of(hold), [cmd_of(hold)] * 3, R.as_matrix(), pos, grip, joints))[0]
                W = self.cal["window"]
                for g, sl, _ in GROUPS:
                    self.rs[g]["e"] = self.rs[g]["e"] + W * r[sl]
        self.model = self.model_demo if self.onset else self.model_warmup
        if self.onset:
            return self._correct_res2(a)
        prev0, lags0, lagsp0, a_pol = self.prev, list(self.lags), list(self.lags_pol), a.copy()
        out = self._correct_res2(a)
        R, pos, grip, joints = prev0
        self.wpend = {"prev": prev0, "X": features(cmd_of(out), lags0, R.as_matrix(), pos, grip, joints),
                      "Xp": features(cmd_of(a_pol), lagsp0, R.as_matrix(), pos, grip, joints),
                      "k": {g: self.dec[0][g][1] for g in self.dec[0]}, "dpol": self.dpol.copy(), "cmd_pol": self.dec[2]}
        return out

    def _update_res2_wrc(self, R, pos, grip, joints):
        if not self.onset and self.wpend is not None and self.exp is not None:
            self.wbuf.append(dict(self.wpend, new=(R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))))
        self.wpend = None
        return self._update_res2(R, pos, grip, joints)

    def _recompute_with(self, model):
        """replay the buffered steps through the relative_res2 statistics with `model`, starting from zero"""
        keep_prev = self.prev
        for g in self.rs:
            self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                          "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                          "c": np.zeros(3), "cc": 0.0, "cy": 0.0, "q": np.zeros(3), "qq": 0.0, "qy": 0.0,
                          "Gr": 0.0, "Gc": 0.0, "Rr": 0.0, "Rc": 0.0}
        self.khist = collections.deque(maxlen=self.cal["window"] + 1); self.k_lag = None
        for rec in list(self.wbuf):
            trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
            dec = {}
            for g, _, _ in GROUPS:
                s = self.rs[g]
                k_raw = float(np.clip(s["sxy"] / s["sxx"], *self.cal[g]["k_clip"])) if s["sxx"] > 0 else 1.0
                dec[g] = (k_raw, rec["k"][g], False, s["e"].copy())
            P = model(np.stack([rec["X"], rec["Xp"]]))
            self.exp, self.exp_pol = P[0], P[-1]
            self.khist.append({g: dec[g][0] for g in dec})
            self.k_lag = self.khist[0] if len(self.khist) == self.khist.maxlen else None
            self.dpol, self.dec, self.prev = rec["dpol"], (dec, trusted, rec["cmd_pol"]), rec["prev"]
            self._update_res2(*rec["new"])
        self.prev = keep_prev
        self.wbuf.clear()

    def _correct_res2_wrd(self, a):
        """relative_res2_wur (warm-up model before the policy's first own command, demo model with restarted
        statistics after it) plus the displacement the warm-up left undone. At the first step after the reset, the
        remaining-settling model predicts where the nominal arm will have settled at the end of the warm-up (the
        state is then the stored scene state, the same with or without a robot-init perturbation). At the policy's
        first own command, the residual between that predicted settled pose and the measured pose is what still has to
        be undone: ~0 when the warm-up correction already restored the arm, large when a big drift is not yet undone.
        It is applied as a decaying offset with the e / W profile of the rate term (sum over steps = the residual), on
        the command before the forward model predicts its effect, so the demo model's statistics see it as commanded
        motion. Only when the first command was repeated (a warm-up regime exists, the settling model's domain).
        No constant other than W."""
        from scipy.spatial.transform import Rotation as Rot
        W = self.cal["window"]
        if self.settled is None and self.prev is not None and not self.onset:
            R0, p0, g0, j0 = self.prev
            D = self.model_settle(features(cmd_of(a), self.lags, R0.as_matrix(), p0, g0, j0))[0]
            self.settled = (p0 + D[:3], Rot.from_rotvec(D[3:]) * R0)
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
            if not self.onset:
                self.n_pre += 1
        if self.onset and not was:
            for g in self.rs:
                self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                              "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                              "c": np.zeros(3), "cc": 0.0, "cy": 0.0, "q": np.zeros(3), "qq": 0.0, "qy": 0.0,
                              "Gr": 0.0, "Gc": 0.0, "Rr": 0.0, "Rc": 0.0}
            self.khist = collections.deque(maxlen=W + 1); self.k_lag = None
            if self.n_pre >= 2 and self.settled is not None:   # the first command was repeated: a warm-up happened
                R, pos, _, _ = self.prev
                self.undo = {"T": self.settled[0] - pos, "R": (self.settled[1] * R.inv()).as_rotvec()}
        self.model = self.model_demo if self.onset else self.model_warmup
        if self.undo is not None:
            trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
            if trusted:
                for g, sl, unit in GROUPS:
                    a[sl] = np.clip(a[sl] + self.undo[g] / W / (self.cal[g]["realization_gain"] * unit), -1, 1)
                self.fired["undo"] = self.fired.get("undo", 0) + 1
            for g in self.undo:
                self.undo[g] = (1 - 1 / W) * self.undo[g]
        return self._correct_res2(a)

    def _correct_res2_wfo(self, a):
        """relative_res2_wrd (warm-up model before the policy's first own command, demo model with restarted statistics
        after it, the displacement the warm-up left undone applied with the e / W profile), with that displacement
        measured from the arm's first observation after the reset instead of a predicted settled pose: the warm-up
        model lets the nominal settling happen while the warm-up runs and cancels any other motion (a robot-init pull);
        at the policy's first command the arm returns to where it was first observed (measured, nothing stored, no
        settling model). No constant other than W."""
        W = self.cal["window"]
        if self.first is None and self.prev is not None and not self.onset:
            self.first = (self.prev[1].copy(), self.prev[0])
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
            if not self.onset:
                self.n_pre += 1
        if self.onset and not was:
            for g in self.rs:
                self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                              "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                              "c": np.zeros(3), "cc": 0.0, "cy": 0.0, "q": np.zeros(3), "qq": 0.0, "qy": 0.0,
                              "Gr": 0.0, "Gc": 0.0, "Rr": 0.0, "Rc": 0.0}
            self.khist = collections.deque(maxlen=W + 1); self.k_lag = None
            if self.n_pre >= 2 and self.first is not None:   # the first command was repeated: a warm-up happened
                R, pos, _, _ = self.prev
                self.undo = {"T": self.first[0] - pos, "R": (self.first[1] * R.inv()).as_rotvec()}
        self.model = self.model_demo if self.onset else self.model_warmup
        if self.undo is not None:
            trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
            if trusted:
                for g, sl, unit in GROUPS:
                    a[sl] = np.clip(a[sl] + self.undo[g] / W / (self.cal[g]["realization_gain"] * unit), -1, 1)
                self.fired["undo"] = self.fired.get("undo", 0) + 1
            for g in self.undo:
                self.undo[g] = (1 - 1 / W) * self.undo[g]
        return self._correct_res2(a)

    def _correct_res2_wst(self, a):
        """relative_res2 with the demo forward model throughout (no warm-up or settling model). Before the policy's first
        own command the evaluator commands the arm to stay still, and relative_res2 cancels the motion the demo model
        does not explain (the settling after the reset, a robot-init pull). At the policy's first own command every
        statistic restarts and the displacement from the first observation that the warm-up left (measured, the arm's
        own start pose; nothing stored) is undone as a decaying offset with the e / W profile, on the command before the
        forward model predicts its effect. Only when the first command was repeated (a warm-up happened). No constant
        other than W."""
        W = self.cal["window"]
        if self.first is None and self.prev is not None and not self.onset:
            self.first = (self.prev[1].copy(), self.prev[0])
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
            if not self.onset:
                self.n_pre += 1
        if self.onset and not was:
            for g in self.rs:
                self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                              "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                              "c": np.zeros(3), "cc": 0.0, "cy": 0.0, "q": np.zeros(3), "qq": 0.0, "qy": 0.0,
                              "Gr": 0.0, "Gc": 0.0, "Rr": 0.0, "Rc": 0.0}
            self.khist = collections.deque(maxlen=W + 1); self.k_lag = None
            if self.n_pre >= 2 and self.first is not None:   # the first command was repeated: a warm-up happened
                R, pos, _, _ = self.prev
                self.undo = {"T": self.first[0] - pos, "R": (self.first[1] * R.inv()).as_rotvec()}
        if self.undo is not None:
            trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
            if trusted:
                for g, sl, unit in GROUPS:
                    a[sl] = np.clip(a[sl] + self.undo[g] / W / (self.cal[g]["realization_gain"] * unit), -1, 1)
                self.fired["undo"] = self.fired.get("undo", 0) + 1
            for g in self.undo:
                self.undo[g] = (1 - 1 / W) * self.undo[g]
        return self._correct_res2(a)

    def _correct_rel_wrd(self, a):
        """relative_res2_wrd's warm-up handling with the "relative" decision: the warm-up model predicts the arm before
        the policy's first own command, at that command the statistics restart (as in relative_res2_wur) and the
        displacement still to be undone w.r.t. the predicted settled pose is applied with the e / W profile (as in
        relative_res2_wrd); afterwards the demo model with the "relative" gain / drift decision. No constant other
        than W."""
        from scipy.spatial.transform import Rotation as Rot
        W = self.cal["window"]
        if self.settled is None and self.prev is not None and not self.onset:
            R0, p0, g0, j0 = self.prev
            D = self.model_settle(features(cmd_of(a), self.lags, R0.as_matrix(), p0, g0, j0))[0]
            self.settled = (p0 + D[:3], Rot.from_rotvec(D[3:]) * R0)
        was = self.onset
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
            if not self.onset:
                self.n_pre += 1
        if self.onset and not was:
            for g in self.rs:
                self.rs[g] = {"e": np.zeros(3), "sxy": 0.0, "sxx": 0.0, "G1": 0.0, "Gk": 0.0, "R0": 0.0, "R1": 0.0,
                              "n": 0.0, "y": np.zeros(3), "yy": 0.0, "m": np.zeros(3), "mm": 0.0, "my": 0.0,
                              "c": np.zeros(3), "cc": 0.0, "cy": 0.0}
            if self.n_pre >= 2 and self.settled is not None:   # the first command was repeated: a warm-up happened
                R, pos, _, _ = self.prev
                self.undo = {"T": self.settled[0] - pos, "R": (self.settled[1] * R.inv()).as_rotvec()}
        self.model = self.model_demo if self.onset else self.model_warmup
        if self.undo is not None:
            trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
            if trusted:
                for g, sl, unit in GROUPS:
                    a[sl] = np.clip(a[sl] + self.undo[g] / W / (self.cal[g]["realization_gain"] * unit), -1, 1)
                self.fired["undo"] = self.fired.get("undo", 0) + 1
            for g in self.undo:
                self.undo[g] = (1 - 1 / W) * self.undo[g]
        return self._correct_rel(a)

    def _correct_res3(self, a):
        """relative_res2 that tracks the policy's intent only from the policy's first own command on. Before it (the
        evaluation's warm-up steps, which repeat one fixed hold command) there is no intent yet: the statistics are
        collected exactly as in relative_res2, but no gain or drift decision is taken and nothing is corrected. Evidence:
        in all 11 small-orbit camera episodes that relative_res2 flipped from success to failure (and the 3 it flipped
        the other way) the two trajectories first diverge at step 2-3 of the warm-up, where relative_res2 cancels the
        nominal arm's settling (0.46 cm / 2.7 deg); the arm then reaches the first policy query 0.36 cm / 2.5 deg away
        from where it settles otherwise, and the robot-aware view synthesis registered a lower robot score in 27 of 34
        episodes. Onset = the first command that differs from the first command after reset; no constant."""
        if not self.onset:
            if self.cmd0 is None:
                self.cmd0 = a.copy()
            self.onset = bool(np.any(a != self.cmd0))
        return self._correct_res2(a, apply=self.onset)

    def _update_res2(self, R, pos, grip, joints):
        if self.prev is not None and self.exp is not None:
            W = self.cal["window"]; lam = 1 - 1 / W
            dec, trusted, cmd_pol = self.dec
            R0, pos0, _, _ = self.prev
            realized = {"T": pos - pos0, "R": (R * R0.inv()).as_rotvec()}
            for g, sl, _ in GROUPS:
                s, y, exp, dc = self.rs[g], realized[g], self.exp[sl], self.dpol[sl]
                k_raw, k, rate_on, e0 = dec[g]
                s["n"] = lam * s["n"] + 1.0; s["y"] = lam * s["y"] + y; s["yy"] = lam * s["yy"] + float(y @ y)
                for key, p in (("m", exp), ("c", cmd_pol[sl]), ("q", self.exp_pol[sl])):
                    s[key] = lam * s[key] + p
                    s[key + key] = lam * s[key + key] + float(p @ p); s[key + "y"] = lam * s[key + "y"] + float(p @ y)
                if not trusted:
                    continue
                tests = [("R", "R0", "R1", y - k * exp, y - k * exp + e0 / W)]
                if self.k_lag is not None:
                    tests.insert(0, ("G", "G1", "Gk", y - exp, y - self.k_lag[g] * exp))
                for t, k0, k1, v0, v1 in tests:
                    s[t + "r"] = lam * s[t + "r"] + float(v0 @ dc); s[t + "c"] = lam * s[t + "c"] + float(dc @ dc)
                    s[k0] = lam * s[k0] + float(v0 @ v0); s[k1] = lam * s[k1] + float(v1 @ v1)
                s["sxy"] = lam * s["sxy"] + float(y @ exp); s["sxx"] = lam * s["sxx"] + float(exp @ exp)
                s["e"] = lam * s["e"] + (k * exp - y)
        self.prev = (R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))

    def _resolution(self, s):
        """What the forward model currently adds over the raw command: window variation the policy's command leaves
        unexplained minus what the model's open-loop prediction of the policy's commands leaves (both with own scale
        and offset). A correction must remove more prediction error than this to count as evidence."""
        return max(0.0, _unexplained(s, "c") - _unexplained(s, "q"))

    def _correct_res(self, a):
        """Resolution-gated threshold-free decision (cal["decision"] == "relative_res"). As "relative" (gain / drift
        term applied while the corrected predictor had the lower window error; same trust gate), but the error a term
        removes must also exceed the model's current resolution (_resolution): the improvement the learned model itself
        makes over the policy's raw command in the same window. An apparent gain or drift smaller than what the model
        resolves is within the model's own approximation error, which on nominal arms is strongly autocorrelated
        (lag-1 0.85) and so wins plain error comparisons about half the time. When the arm is not commanded to move
        (robot-init drift during idle steps) the resolution is ~0 and any real evidence acts. The drift term is
        converted with realization_gain only (not / k): without the demo sxx_min gate, k of a still arm is 0/0
        (clipped to 0.25 or 4) and would scale the drift cancellation by chance. No constants other than W."""
        W = self.cal["window"]
        self.fired["steps"] += 1
        cmd_pol = cmd_of(a)
        trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
        dec = {}
        for g, sl, unit in GROUPS:
            c, s = self.cal[g], self.rs[g]
            k_raw = float(np.clip(s["sxy"] / s["sxx"], *c["k_clip"])) if s["sxx"] > 0 else 1.0
            res = self._resolution(s)
            k = k_raw if (s["G1"] - s["Gk"]) > res else 1.0
            rate_on = bool((s["R0"] - s["R1"]) > res)
            dec[g] = (k_raw, k, rate_on, s["e"].copy())
            if not trusted:
                continue
            if k != 1.0:
                a[sl] = a[sl] / k; self.fired["gain"] += 1; self.fired["gain_" + g] += 1
            if rate_on:
                a[sl] = a[sl] + s["e"] / W / (1.0 * c["realization_gain"] * unit); self.fired["rate"] += 1; self.fired["rate_" + g] += 1
            a[sl] = np.clip(a[sl], -1, 1)
        if not trusted:
            self.fired["ood"] = self.fired.get("ood", 0) + 1
        R, pos, grip, joints = self.prev
        cmd = cmd_of(a)
        P = self.model(np.stack([features(cmd, self.lags, R.as_matrix(), pos, grip, joints),
                                 features(cmd_pol, self.lags_pol, R.as_matrix(), pos, grip, joints)]))
        self.exp, self.exp_pol = P[0], P[-1]
        self.dec = (dec, trusted, cmd_pol)
        self.lags = [cmd] + self.lags[:2]
        self.lags_pol = [cmd_pol] + self.lags_pol[:2]
        return a

    def _update_res(self, R, pos, grip, joints):
        if self.prev is not None and self.exp is not None:
            W = self.cal["window"]; lam = 1 - 1 / W
            dec, trusted, cmd_pol = self.dec
            R0, pos0, _, _ = self.prev
            realized = {"T": pos - pos0, "R": (R * R0.inv()).as_rotvec()}
            for g, sl, _ in GROUPS:
                s, y, exp = self.rs[g], realized[g], self.exp[sl]
                k_raw, k, rate_on, e0 = dec[g]
                s["n"] = lam * s["n"] + 1.0; s["y"] = lam * s["y"] + y; s["yy"] = lam * s["yy"] + float(y @ y)
                for key, p in (("m", exp), ("c", cmd_pol[sl]), ("q", self.exp_pol[sl])):
                    s[key] = lam * s[key] + p
                    s[key + key] = lam * s[key + key] + float(p @ p); s[key + "y"] = lam * s[key + "y"] + float(p @ y)
                if not trusted:
                    continue
                for k0, k1, v0, v1 in (("G1", "Gk", y - exp, y - k_raw * exp), ("R0", "R1", y - k * exp, y - k * exp + e0 / W)):
                    s[k0] = lam * s[k0] + float(v0 @ v0); s[k1] = lam * s[k1] + float(v1 @ v1)
                s["sxy"] = lam * s["sxy"] + float(y @ exp); s["sxx"] = lam * s["sxx"] + float(exp @ exp)
                s["e"] = lam * s["e"] + (k * exp - y)
        self.prev = (R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))

    def _correct_rel(self, a):
        """Threshold-free decision (cal["decision"] == "relative"); a = float64 copy of the policy command. Decisions
        use the error accumulators up to the previous step; ties (e.g. no evidence yet) mean no correction, trusted."""
        W = self.cal["window"]
        self.fired["steps"] += 1
        cmd_pol = cmd_of(a)
        # trust: the policy's command alone (own scale and offset) explains the window's motion better than the model
        trusted = not any(_unexplained(s, "c") < _unexplained(s, "m") for s in self.rs.values())
        dec = {}
        for g, sl, unit in GROUPS:
            c, s = self.cal[g], self.rs[g]
            k_raw = float(np.clip(s["sxy"] / s["sxx"], *c["k_clip"])) if s["sxx"] > 0 else 1.0
            k = k_raw if s["Gk"] < s["G1"] else 1.0     # gain only while the k-scaled model predicted better
            rate_on = bool(s["R1"] < s["R0"])          # drift term only while adding it predicted better
            dec[g] = (k_raw, k, rate_on, s["e"].copy())
            if not trusted:
                continue
            if k != 1.0:
                a[sl] = a[sl] / k; self.fired["gain"] += 1; self.fired["gain_" + g] += 1
            if rate_on:
                a[sl] = a[sl] + s["e"] / W / (k * c["realization_gain"] * unit); self.fired["rate"] += 1; self.fired["rate_" + g] += 1
            a[sl] = np.clip(a[sl], -1, 1)
        if not trusted:   # same counter as the joint OOD gate: correction skipped, statistics frozen for this step
            self.fired["ood"] = self.fired.get("ood", 0) + 1
        R, pos, grip, joints = self.prev
        cmd = cmd_of(a)
        self.exp = self.model(features(cmd, self.lags, R.as_matrix(), pos, grip, joints))[0]
        self.dec = (dec, trusted, cmd_pol)
        self.lags = [cmd] + self.lags[:2]
        return a

    def _update_rel(self, R, pos, grip, joints):
        if self.prev is not None and self.exp is not None:
            W = self.cal["window"]; lam = 1 - 1 / W
            dec, trusted, cmd_pol = self.dec
            R0, pos0, _, _ = self.prev
            realized = {"T": pos - pos0, "R": (R * R0.inv()).as_rotvec()}
            for g, sl, _ in GROUPS:
                s, y, exp = self.rs[g], realized[g], self.exp[sl]
                k_raw, k, rate_on, e0 = dec[g]
                sq = lambda p: float((y - p) @ (y - p))
                # trust moments (always updated, so trust can return): model prediction for the executed command,
                # and the policy's own command (the executed one carries the correction the model computed)
                s["n"] = lam * s["n"] + 1.0; s["y"] = lam * s["y"] + y; s["yy"] = lam * s["yy"] + float(y @ y)
                for key, p in (("m", exp), ("c", cmd_pol[sl])):
                    s[key] = lam * s[key] + p
                    s[key + key] = lam * s[key + key] + float(p @ p); s[key + "y"] = lam * s[key + "y"] + float(p @ y)
                if not trusted:
                    continue
                s["G1"] = lam * s["G1"] + sq(exp); s["Gk"] = lam * s["Gk"] + sq(k_raw * exp)
                s["R0"] = lam * s["R0"] + sq(k * exp); s["R1"] = lam * s["R1"] + sq(k * exp - e0 / W)
                s["sxy"] = lam * s["sxy"] + float(y @ exp); s["sxx"] = lam * s["sxx"] + float(exp @ exp)
                s["e"] = lam * s["e"] + (k * exp - y)
        self.prev = (R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))

    def _correct_prop(self, a):
        """Proportional threshold-free decision (cal["decision"] == "relative_prop"): same statistics and competing
        predictors as "relative", but every correction is applied in proportion to the fraction of the window's
        prediction error it removes (weights in [0, 1], 0 without evidence, -> 1 when the alternative explains all):
          w_k = max(0, (G1 - Gk) / G1)      gain   k_eff = 1 + (k - 1) w_k
          w_e = max(0, (R0 - R1) / R0)      drift  cancellation e / W scaled by w_e
          w_t = 1 - max(0, (U_m - U_c) / U_m) = min(1, U_c / U_m)
                                            trust  whole correction scaled by w_t (U = window variation left
                                                   unexplained after own scale + offset; c = policy command, m = model)
        Trust is reduced only by evidence against the model, as in "relative" (distrust needs evidence). The symmetric
        form max(0, (U_c - U_m) / U_c) is ~0 whenever the arm is not commanded to move (neither predictor explains a
        drift of a still arm), which switched the correction off exactly during robot-init drift (CPU sim: 8.4 deg left
        vs 3.9 deg). Statistics are frozen only at w_t = 0 (the command explains everything the model does not; as the
        joint OOD gate). Counters are effective (weighted): gain_* += w_t w_k, rate_* += w_t w_e, ood += 1 - w_t."""
        W = self.cal["window"]
        self.fired["steps"] += 1
        a_pol = a.copy()
        cmd_pol = cmd_of(a)
        uc = [_unexplained(s, "c") for s in self.rs.values()]; um = [_unexplained(s, "m") for s in self.rs.values()]
        # trust: reduced only by evidence AGAINST the model, w_t = 1 - max(0, (U_m - U_c) / U_m), weakest group decides
        wt = min((min(1.0, c_ / m_) if m_ > 0 else 1.0) for c_, m_ in zip(uc, um))
        dec = {}
        for g, sl, unit in GROUPS:
            c, s = self.cal[g], self.rs[g]
            k_raw = float(np.clip(s["sxy"] / s["sxx"], *c["k_clip"])) if s["sxx"] > 0 else 1.0
            wk = max(0.0, (s["G1"] - s["Gk"]) / s["G1"]) if s["G1"] > 0 else 0.0
            we = max(0.0, (s["R0"] - s["R1"]) / s["R0"]) if s["R0"] > 0 else 0.0
            k = 1.0 + (k_raw - 1.0) * wk
            dec[g] = (k_raw, k, we, s["e"].copy())
            if wt > 0:
                full = a[sl] / k + we * s["e"] / W / (k * c["realization_gain"] * unit)
                a[sl] = a_pol[sl] + wt * (np.clip(full, -1, 1) - a_pol[sl])
                self.fired["gain"] += wt * wk; self.fired["gain_" + g] += wt * wk
                self.fired["rate"] += wt * we; self.fired["rate_" + g] += wt * we
        self.fired["ood"] = self.fired.get("ood", 0) + (1.0 - wt)
        R, pos, grip, joints = self.prev
        cmd = cmd_of(a)
        self.exp = self.model(features(cmd, self.lags, R.as_matrix(), pos, grip, joints))[0]
        self.dec = (dec, wt, cmd_pol)
        self.lags = [cmd] + self.lags[:2]
        return a

    def _update_prop(self, R, pos, grip, joints):
        if self.prev is not None and self.exp is not None:
            W = self.cal["window"]; lam = 1 - 1 / W
            dec, wt, cmd_pol = self.dec
            R0, pos0, _, _ = self.prev
            realized = {"T": pos - pos0, "R": (R * R0.inv()).as_rotvec()}
            for g, sl, _ in GROUPS:
                s, y, exp = self.rs[g], realized[g], self.exp[sl]
                k_raw, k, we, e0 = dec[g]
                sq = lambda p: float((y - p) @ (y - p))
                s["n"] = lam * s["n"] + 1.0; s["y"] = lam * s["y"] + y; s["yy"] = lam * s["yy"] + float(y @ y)
                for key, p in (("m", exp), ("c", cmd_pol[sl])):
                    s[key] = lam * s[key] + p
                    s[key + key] = lam * s[key + key] + float(p @ p); s[key + "y"] = lam * s[key + "y"] + float(p @ y)
                if wt == 0:
                    continue
                s["G1"] = lam * s["G1"] + sq(exp); s["Gk"] = lam * s["Gk"] + sq(k_raw * exp)
                s["R0"] = lam * s["R0"] + sq(k * exp); s["R1"] = lam * s["R1"] + sq(k * exp - e0 / W)
                s["sxy"] = lam * s["sxy"] + float(y @ exp); s["sxx"] = lam * s["sxx"] + float(exp @ exp)
                s["e"] = lam * s["e"] + (k * exp - y)
        self.prev = (R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))

    def _k(self, g):
        c, s = self.cal[g], self.st[g]
        if self.ablation == "rate_only":   # no gain compensation; the rate statistic then also absorbs gain errors
            return 1.0
        if s["sxx"] < c["sxx_min"]:   # kept in every variant: too little intended motion to estimate a gain from
            return 1.0
        k = s["sxy"] / s["sxx"]
        if self.ablation == "always_on":   # no demo band: use the online estimate as is
            return float(np.clip(k, *c["k_clip"]))
        return float(np.clip(k, *c["k_clip"])) if (k < c["k_lo"] or k > c["k_hi"]) else 1.0

    def correct(self, action):
        a = np.array(action, dtype=np.float64)
        if self.prev is None:
            return a
        if self.decision == "relative":
            return self._correct_rel(a)
        if self.decision == "relative_prop":
            return self._correct_prop(a)
        if self.decision == "relative_res":
            return self._correct_res(a)
        if self.decision == "relative_res2":
            return self._correct_res2(a)
        if self.decision == "relative_res3":
            return self._correct_res3(a)
        if self.decision == "relative_res2_wus":
            return self._correct_res2_wus(a)
        if self.decision == "relative_res2_wur":
            return self._correct_res2_wur(a)
        if self.decision in ("relative_res2_wrc", "relative_res2_wpr"):
            return self._correct_res2_wrc(a)
        if self.decision == "relative_res2_wrd":
            return self._correct_res2_wrd(a)
        if self.decision == "relative_wrd":
            return self._correct_rel_wrd(a)
        if self.decision == "relative_res2_wst":
            return self._correct_res2_wst(a)
        if self.decision == "relative_res2_wfo":
            return self._correct_res2_wfo(a)
        self.fired["steps"] += 1
        ood = self.cal.get("ood")
        if ood is not None:   # trust the forward model only where the training demos put the arm
            dj = self.prev[3] - np.asarray(ood["joints_mean"])
            if float(dj @ np.asarray(ood["joints_prec"]) @ dj) > ood["thresh"]:
                self.fired["ood"] = self.fired.get("ood", 0) + 1
                self.exp = None   # statistics are frozen for this step
                self.lags = [cmd_of(a)] + self.lags[:2]
                return a
        for g, sl, unit in GROUPS:
            c, s = self.cal[g], self.st[g]
            k = self._k(g)
            if k != 1.0:
                a[sl] = a[sl] / k; self.fired["gain"] += 1; self.fired["gain_" + g] += 1
            if self.ablation == "gain_only":
                rate_on = False
            elif self.ablation == "always_on":   # no dead band
                rate_on = True
            else:
                rate_on = np.linalg.norm(s["e"]) > c["deadband"]
            if rate_on:
                a[sl] = a[sl] + s["e"] / c["tau"] / (k * c["realization_gain"] * unit); self.fired["rate"] += 1; self.fired["rate_" + g] += 1
            a[sl] = np.clip(a[sl], -1, 1)
        R, pos, grip, joints = self.prev
        cmd = cmd_of(a)
        self.exp = self.model(features(cmd, self.lags, R.as_matrix(), pos, grip, joints))[0]
        self.lags = [cmd] + self.lags[:2]
        return a

    def update(self, R, pos, grip, joints):
        if self.decision in ("relative", "relative_wrd"):
            return self._update_rel(R, pos, grip, joints)
        if self.decision == "relative_prop":
            return self._update_prop(R, pos, grip, joints)
        if self.decision == "relative_res":
            return self._update_res(R, pos, grip, joints)
        if self.decision in ("relative_res2", "relative_res3", "relative_res2_wus", "relative_res2_wur", "relative_res2_wrd", "relative_res2_wst", "relative_res2_wfo"):
            return self._update_res2(R, pos, grip, joints)
        if self.decision in ("relative_res2_wrc", "relative_res2_wpr"):
            return self._update_res2_wrc(R, pos, grip, joints)
        if self.prev is not None and self.exp is not None:
            R0, pos0, _, _ = self.prev
            realized = {"T": pos - pos0, "R": (R * R0.inv()).as_rotvec()}
            for g, sl, _ in GROUPS:
                c, s = self.cal[g], self.st[g]
                exp = self.exp[sl]; lam = 1 - 1 / c["tau_k"]
                s["sxy"] = lam * s["sxy"] + float(realized[g] @ exp); s["sxx"] = lam * s["sxx"] + float(exp @ exp)
                s["e"] = (1 - 1 / c["tau"]) * s["e"] + (self._k(g) * exp - realized[g])
        self.prev = (R, np.asarray(pos, float), np.asarray(grip, float), np.asarray(joints, float))


def load_demos(dataset):
    """Per demo episode: (features X [T-1, d], realized motion Y [T-1, 6], joint positions [T, 7])."""
    import tensorflow_datasets as tfds
    from robosuite.utils.transform_utils import axisangle2quat
    from scipy.spatial.transform import Rotation as Rot
    root = os.path.join(os.environ["VLA_HOME"], "VLA-Adapter/data/libero", dataset, "1.0.0")
    D = []
    for ep in tfds.builder_from_directory(root).as_dataset(split="train"):
        st = list(ep["steps"].as_numpy_iterator())
        s = np.stack([x["observation"]["state"] for x in st]); q = np.stack([x["observation"]["joint_state"] for x in st])
        a = np.stack([x["action"] for x in st])
        R = Rot.from_quat([axisangle2quat(x[3:6]) for x in s])
        cmds = [cmd_of(x) for x in a[:-1]]
        X, lags = [], [np.zeros(7)] * 3
        for t in range(len(cmds)):
            X.append(features(cmds[t], lags, R[t].as_matrix(), s[t, :3], s[t, 6:8], q[t])); lags = [cmds[t]] + lags[:2]
        D.append((np.asarray(X), np.hstack([s[1:, :3] - s[:-1, :3], (R[1:] * R[:-1].inv()).as_rotvec()]), q))
    return D


def null_statistics(model, ho, Ytr_mean, g, sl, tau, tau_k, rule=None):
    """Gain / rate statistics of the run-time detector on held-out demos ho = [(X, Y), ...] (prediction = model(X)).
    rule = None: derive sxx_min / k_lo / k_hi from these demos (fit); otherwise apply the given rule (evaluation of an
    existing calibration on other held-out demos). Returns (rule, rate errors |e| per step, rss, tss)."""
    lam = 1 - 1 / tau_k
    preds = [(model(X), y) for X, y in ho]
    if rule is None:
        sxx_all, k_all = [], []
        for p, y in preds:
            sxy = sxx = 0.0
            for t in range(len(y)):
                sxy = lam * sxy + float(y[t, sl] @ p[t, sl]); sxx = lam * sxx + float(p[t, sl] @ p[t, sl])
                sxx_all.append(sxx); k_all.append(sxy / sxx if sxx > 0 else 1.0)
        sxx_all, k_all = np.asarray(sxx_all), np.asarray(k_all)
        sxx_min = float(np.percentile(sxx_all, 25)); moving = k_all[sxx_all >= sxx_min]
        rule = {"sxx_min": sxx_min, "k_lo": float(np.percentile(moving, 0.5)), "k_hi": float(np.percentile(moving, 99.5))}
    errs, rss, tss = [], 0.0, 0.0
    for p, y in preds:
        sxy = sxx = 0.0; e = np.zeros(3)
        rss += ((p[:, sl] - y[:, sl]) ** 2).sum(); tss += ((y[:, sl] - Ytr_mean[sl]) ** 2).sum()
        for t in range(len(y)):
            sxy = lam * sxy + float(y[t, sl] @ p[t, sl]); sxx = lam * sxx + float(p[t, sl] @ p[t, sl])
            k = sxy / sxx if sxx >= rule["sxx_min"] else 1.0
            k = k if (k < rule["k_lo"] or k > rule["k_hi"]) else 1.0
            e = (1 - 1 / tau) * e + (k * p[t, sl] - y[t, sl]); errs.append(np.linalg.norm(e))
    return rule, np.asarray(errs), rss, tss


def fit(dataset, out, holdout=0.12, tau=8, tau_k=24, epochs=60, ood=False):
    """dataset: one RLDS name or several, comma-separated (same robot and controller, e.g. the four LIBERO suites).
    Each dataset is split on its own with the single-dataset rule (rng(0) permutation, first 12% held out), so with
    several datasets every suite holds out exactly the episodes its own single-suite fit held out; the network is fit on
    the union of the training parts and the null distributions are taken over the union of the held-out parts.
    With one dataset the computation is the original single-suite fit. ood=True also writes <out>_ood.json: the same
    settings plus the joint out-of-distribution gate (Mahalanobis^2 of the arm joints w.r.t. the training-part joints,
    covariance + 1e-6 I; threshold = 99.5th percentile over the held-out demos' steps)."""
    import tensorflow as tf
    import torch
    tf.config.set_visible_devices([], "GPU")
    names = dataset.split(",") if isinstance(dataset, str) else list(dataset)
    parts = {}   # name -> (episodes, held-out indices, training indices)
    for name in names:
        D = load_demos(name)
        rng = np.random.default_rng(0); order = rng.permutation(len(D)); n_ho = int(len(D) * holdout)
        parts[name] = (D, order[:n_ho], order[n_ho:])
    Xtr = np.concatenate([D[i][0] for D, _, tr in parts.values() for i in tr])
    Ytr = np.concatenate([D[i][1] for D, _, tr in parts.values() for i in tr])
    mu, sd, ysd = Xtr.mean(0), Xtr.std(0) + 1e-8, Ytr.std(0) + 1e-8
    torch.manual_seed(0)
    net = make_net(Xtr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Ytr / ysd, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]; loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    torch.save({"state": net.state_dict(), "d_in": Xtr.shape[1], "mu": mu, "sd": sd, "ysd": ysd}, out + ".pt")
    model = Model(out + ".pt")
    n_tr = sum(len(tr) for _, _, tr in parts.values()); n_ho = sum(len(ho) for _, ho, _ in parts.values())
    cal = {"mode": "intent_mlp", "model": os.path.abspath(out + ".pt"), "dataset": ",".join(names),
           "n_train_episodes": int(n_tr), "n_heldout_episodes": int(n_ho)}
    ho_all = [(D[i][0], D[i][1]) for D, ho, _ in parts.values() for i in ho]
    Ymean = Ytr.mean(0)
    for g, sl, _ in GROUPS:
        rule, errs, rss, tss = null_statistics(model, ho_all, Ymean, g, sl, tau, tau_k)
        x = Xtr[:, sl]   # realization gain of the commanded motion (features start with the commands)
        cal[g] = {"tau": tau, "tau_k": tau_k, "realization_gain": float((x * Ytr[:, sl]).sum() / (x * x).sum()),
                  "sxx_min": rule["sxx_min"], "k_lo": rule["k_lo"], "k_hi": rule["k_hi"], "k_clip": [0.25, 4.0],
                  "deadband": float(np.percentile(errs, 99)), "heldout_r2": float(1 - rss / tss)}
    if len(names) > 1:   # per-suite diagnostics on each suite's own held-out demos (pooled rule, pooled model)
        cal["per_dataset"] = {}
        for name, (D, ho, tr) in parts.items():
            d = {"n_train_episodes": int(len(tr)), "n_heldout_episodes": int(len(ho))}
            ho_d = [(D[i][0], D[i][1]) for i in ho]
            Ytr_d = np.concatenate([D[i][1] for i in tr])
            for g, sl, _ in GROUPS:
                _, errs, rss, tss = null_statistics(model, ho_d, Ytr_d.mean(0), g, sl, tau, tau_k, rule=cal[g])
                d[g] = {"heldout_r2": float(1 - rss / tss), "deadband_p99_own": float(np.percentile(errs, 99)),
                        "rate_false_alarm_at_pooled_deadband": float((errs > cal[g]["deadband"]).mean())}
            cal["per_dataset"][name] = d
    source = f"training demonstrations of {', '.join(names)} only; no evaluation rollouts"
    with open(out + ".json", "x") as f:
        json.dump({"source": source, "feedback": cal}, f, indent=1)
    if ood:
        J = np.concatenate([D[i][2] for D, _, tr in parts.values() for i in tr])
        j_mean = J.mean(0); prec = np.linalg.inv(np.cov(J.T) + 1e-6 * np.eye(J.shape[1]))
        m2 = lambda Q: np.einsum("ij,jk,ik->i", Q - j_mean, prec, Q - j_mean)
        H = np.concatenate([D[i][2] for D, ho, _ in parts.values() for i in ho])
        cal["ood"] = {"joints_mean": j_mean.tolist(), "joints_prec": prec.tolist(), "thresh": float(np.percentile(m2(H), 99.5)),
                      "rule": "skip correction (and freeze statistics) while Mahalanobis^2 of the arm joints exceeds the "
                              "99.5th percentile of held-out training demos"}
        if len(names) > 1:
            for name, (D, ho, _) in parts.items():
                v = m2(np.concatenate([D[i][2] for i in ho]))
                cal["per_dataset"][name]["ood"] = {"heldout_p99_5": float(np.percentile(v, 99.5)),
                                                   "heldout_rate_above_pooled_thresh": float((v > cal["ood"]["thresh"]).mean())}
        with open(out + "_ood.json", "x") as f:
            json.dump({"source": source, "feedback": cal}, f, indent=1)
    print(json.dumps({k: cal[k] for k in ("T", "R", "ood", "per_dataset") if k in cal}, indent=1))


def ablate(base, ablation, out, holdout=0.12):
    """Calibration json for one ablation variant, derived from an existing calibration `base` (same datasets, tau,
    tau_k, k_clip and joint OOD gate). Thresholds a variant uses differently are refit with the same demo split as fit()
    (per dataset: rng(0) permutation, first 12% held out; training demos only):
      identity_model: realization gains on the training part (as in fit), then sxx_min / k_lo / k_hi / dead band /
                      held-out R2 from the held-out part with expected motion = realization_gain * commanded offset;
      rate_only:      dead band = 99th percentile of |e| on the held-out part with k fixed to 1 (base MLP model);
      always_on, gain_only: no threshold is refit (always_on uses only k_clip and sxx_min, gain_only the base band)."""
    assert ablation in ABLATIONS[1:], ablation
    src = json.loads(open(base).read())
    cal = json.loads(json.dumps(src["feedback"]))
    assert cal.get("mode") == "intent_mlp" and "ablation" not in cal, "base must be a plain intent_mlp calibration"
    cal["ablation"] = ablation
    cal["ablation_base"] = os.path.abspath(base)
    refit = {}
    if ablation in ("identity_model", "rate_only"):
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
        parts = {}
        for name in cal["dataset"].split(","):
            D = load_demos(name)
            rng = np.random.default_rng(0); order = rng.permutation(len(D)); n_ho = int(len(D) * holdout)
            parts[name] = (D, order[:n_ho], order[n_ho:])
        n_tr = sum(len(tr) for _, _, tr in parts.values()); n_ho = sum(len(ho) for _, ho, _ in parts.values())
        assert (n_tr, n_ho) == (cal["n_train_episodes"], cal["n_heldout_episodes"]), "demo split differs from the base fit"
        Xtr = np.concatenate([D[i][0] for D, _, tr in parts.values() for i in tr])
        Ytr = np.concatenate([D[i][1] for D, _, tr in parts.values() for i in tr])
        ho_all = [(D[i][0], D[i][1]) for D, ho, _ in parts.values() for i in ho]
        rg = {}
        for g, sl, _ in GROUPS:
            x = Xtr[:, sl]
            rg[g] = float((x * Ytr[:, sl]).sum() / (x * x).sum())
            refit[g] = {"realization_gain_recomputed": rg[g], "realization_gain_base": cal[g]["realization_gain"]}
        if ablation == "identity_model":
            model = IdentityModel(rg["T"], rg["R"])
            cal["model"] = None   # no learned forward model
        else:
            model = Model(cal["model"])
        never = {"sxx_min": np.inf, "k_lo": -np.inf, "k_hi": np.inf}   # k = 1 at every step
        for g, sl, _ in GROUPS:
            c = cal[g]
            if ablation == "identity_model":
                rule, errs, rss, tss = null_statistics(model, ho_all, Ytr.mean(0), g, sl, c["tau"], c["tau_k"])
                refit[g].update({k: c[k] for k in ("sxx_min", "k_lo", "k_hi", "deadband", "heldout_r2")})   # base values
                c.update(realization_gain=rg[g], sxx_min=rule["sxx_min"], k_lo=rule["k_lo"], k_hi=rule["k_hi"],
                         deadband=float(np.percentile(errs, 99)), heldout_r2=float(1 - rss / tss))
            else:
                _, errs, _, _ = null_statistics(model, ho_all, Ytr.mean(0), g, sl, c["tau"], c["tau_k"], rule=never)
                refit[g]["deadband_base"] = c["deadband"]
                c["deadband"] = float(np.percentile(errs, 99))
        cal.pop("per_dataset", None)   # diagnostics of the base model; not recomputed here
    cal["ablation_refit"] = refit
    with open(out, "x") as f:
        json.dump({"source": src["source"] + f"; ablation '{ablation}' derived from {os.path.basename(base)}",
                   "feedback": cal}, f, indent=1)
    print(json.dumps({k: cal[k] for k in ("ablation", "T", "R", "ablation_refit")}, indent=1))


REL_DROP = ("tau", "tau_k", "sxx_min", "k_lo", "k_hi", "deadband")   # training-demo thresholds / time constants of v2


def relative_cal(base_cal, window=8, decision="relative"):
    """Calibration dict of the threshold-free decision from a plain intent_mlp calibration dict (same model)."""
    cal = json.loads(json.dumps(base_cal))
    assert cal.get("mode") == "intent_mlp" and "ablation" not in cal and "decision" not in cal, "need a plain intent_mlp calibration"
    removed = {g: {k: cal[g].pop(k) for k in REL_DROP if k in cal[g]} for g, _, _ in GROUPS}
    if "ood" in cal:
        removed["ood_thresh"] = cal.pop("ood")["thresh"]
    cal.pop("per_dataset", None)
    assert decision in DECISIONS[1:], decision
    cal.update(decision=decision, window=int(window),
               window_source="policy execution structure: actions executed open-loop per policy query (LIBERO action "
                             "chunk, NUM_ACTIONS_CHUNK = num_open_loop_steps = 8 for VLA-Adapter and OpenVLA-OFT); used as "
                             "the leaky time constant of k, e and all prediction-error accumulators",
               baseline="model-free: the policy's commanded OSC goal offset (output_max * action = cmd7[:6], before the "
                        "correction), with its own scale and offset over the window exactly like the model's; no state, "
                        "no demonstrations",
               relative_removed=removed)
    return cal


def relative(base, out, window=8, decision="relative", window_source=None):
    src = json.loads(open(base).read())
    cal = relative_cal(src["feedback"], window, decision)
    if window_source:
        cal["window_source"] = window_source
    cal["relative_base"] = os.path.abspath(base)
    with open(out, "x") as f:
        json.dump({"source": src["source"] + f"; threshold-free decision derived from {os.path.basename(base)} (forward "
                   "model and realization gains only; every demo threshold removed)", "feedback": cal}, f, indent=1)
    print(json.dumps({k: cal[k] for k in ("decision", "window", "T", "R", "relative_removed")}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "relative":
        import argparse
        p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--base"); p.add_argument("--out")
        p.add_argument("--window", type=int, default=8, help="policy's executed action chunk length")
        p.add_argument("--decision", default="relative", choices=DECISIONS[1:])
        p.add_argument("--window_source", default="", help="override the documented origin of the window")
        a = p.parse_args(); relative(a.base, a.out, a.window, a.decision, a.window_source)
    if sys.argv[1] == "ablate":
        import argparse
        p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--base"); p.add_argument("--out")
        p.add_argument("--ablation", choices=[a for a in ABLATIONS if a])
        a = p.parse_args(); ablate(a.base, a.ablation, a.out)
    if sys.argv[1] == "fit":
        import argparse
        p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--dataset", help="one or several (comma-separated)")
        p.add_argument("--out"); p.add_argument("--ood", action="store_true", help="also write <out>_ood.json (joint OOD gate)")
        a = p.parse_args(); fit(a.dataset, a.out, ood=a.ood)
