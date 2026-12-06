"""Supporting algorithm 2: fuzzy logic (Tutorial 2, scikit-fuzzy).

Three small fuzzy systems turn numbers into decisions a family or clinician
can read, and close the home-practice loop:
  1. SeveritySystem   : NN probability + slowness + voice instability -> severity 0-100
  2. FollowUpSystem   : decline vs own baseline (in units of the minimal detectable
                        change, MDC) + less speaking + missed practice
                        -> "suggest a follow-up visit" level 0-100
  3. DifficultyController : recent success rate -> make practice easier / same / harder,
                        aiming at about 80 % success so patients stay motivated.
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def clinical_indices(z):
    """Collapse control-normalised feature z-scores (dict name->z) into two
    interpretable indices, each in 0..4 "standard deviations from typical"."""
    g = lambda k: float(z.get(k, 0.0)) if np.isfinite(z.get(k, 0.0)) else 0.0
    slowness = np.mean([max(0, -g("speech_rate")), max(0, g("pause_ratio")), max(0, g("pause_rate"))])
    instability = np.mean([abs(g("f0_std_st")), max(0, g("jitter_local")),
                           max(0, g("shimmer_local")), max(0, -g("hnr_db")),
                           abs(g("intensity_std_db"))])
    return float(np.clip(slowness, 0, 4)), float(np.clip(instability, 0, 4))


def severity_band(score):
    return ("minimal" if score < 30 else "mild" if score < 50
            else "moderate" if score < 70 else "severe")


class SeveritySystem:
    def __init__(self):
        p = ctrl.Antecedent(np.linspace(0, 1, 101), "p")
        slow = ctrl.Antecedent(np.linspace(0, 4, 81), "slowness")
        inst = ctrl.Antecedent(np.linspace(0, 4, 81), "instability")
        sev = ctrl.Consequent(np.linspace(0, 100, 101), "severity")
        p["low"] = fuzz.trimf(p.universe, [0, 0, 0.5])
        p["medium"] = fuzz.trimf(p.universe, [0.2, 0.5, 0.8])
        p["high"] = fuzz.trimf(p.universe, [0.5, 1, 1])
        for v in (slow, inst):
            v["low"] = fuzz.trimf(v.universe, [0, 0, 1.5])
            v["medium"] = fuzz.trimf(v.universe, [0.5, 1.5, 2.5])
            v["high"] = fuzz.trapmf(v.universe, [1.5, 2.5, 4, 4])
        sev["minimal"] = fuzz.trimf(sev.universe, [0, 0, 35])
        sev["mild"] = fuzz.trimf(sev.universe, [15, 40, 65])
        sev["moderate"] = fuzz.trimf(sev.universe, [45, 65, 85])
        sev["severe"] = fuzz.trimf(sev.universe, [70, 100, 100])
        self.vars = dict(p=p, slowness=slow, instability=inst, severity=sev)
        self.rules = [
            ctrl.Rule(p["low"], sev["minimal"]),
            ctrl.Rule(p["medium"], sev["mild"]),
            ctrl.Rule(p["high"], sev["moderate"]),
            ctrl.Rule(p["low"] & (slow["high"] | inst["high"]), sev["mild"]),
            ctrl.Rule(p["medium"] & (slow["medium"] | inst["medium"]), sev["moderate"]),
            ctrl.Rule(p["medium"] & slow["high"] & inst["high"], sev["severe"]),
            ctrl.Rule(p["high"] & (slow["medium"] | inst["medium"]), sev["severe"]),
            ctrl.Rule(p["high"] & (slow["high"] | inst["high"]), sev["severe"]),
        ]
        self.system = ctrl.ControlSystem(self.rules)

    def __call__(self, p, slowness, instability):
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["p"] = float(np.clip(p, 0, 1))
        sim.input["slowness"] = float(np.clip(slowness, 0, 4))
        sim.input["instability"] = float(np.clip(instability, 0, 4))
        sim.compute()
        return float(sim.output["severity"])


class FollowUpSystem:
    """Inputs are measured against the patient's OWN baseline (first sessions of use).

    `decline` is the drop of the weekly score below the baseline divided by the MDC95
    (minimal detectable change). Below 1 MDC the change is within measurement noise,
    so a single noisy week cannot trigger a visit on its own."""

    def __init__(self):
        dec = ctrl.Antecedent(np.linspace(0, 3, 61), "decline")         # MDCs worse than own baseline
        drop = ctrl.Antecedent(np.linspace(0, 80, 81), "speak_drop")    # % less speaking time
        miss = ctrl.Antecedent(np.linspace(0, 7, 71), "missed_days")    # days without practice this week
        alert = ctrl.Consequent(np.linspace(0, 100, 101), "alert")
        dec["none"] = fuzz.trimf(dec.universe, [0, 0, 0.8])            # within noise
        dec["some"] = fuzz.trimf(dec.universe, [0.5, 1, 1.5])          # just past the MDC
        dec["large"] = fuzz.trapmf(dec.universe, [1, 1.5, 3, 3])        # clearly real decline
        dec["some+"] = fuzz.trapmf(dec.universe, [0.5, 1, 3, 3])        # "at least some"
        drop["none"] = fuzz.trimf(drop.universe, [0, 0, 15])
        drop["some+"] = fuzz.trapmf(drop.universe, [10, 25, 80, 80])
        drop["large"] = fuzz.trapmf(drop.universe, [25, 45, 80, 80])
        miss["few"] = fuzz.trapmf(miss.universe, [0, 0, 2, 3])          # 5+ sessions a week is fine
        miss["some+"] = fuzz.trapmf(miss.universe, [2, 4, 7, 7])
        alert["none"] = fuzz.trimf(alert.universe, [0, 0, 40])
        alert["watch"] = fuzz.trimf(alert.universe, [25, 50, 75])
        alert["visit"] = fuzz.trimf(alert.universe, [60, 100, 100])
        self.vars = dict(decline=dec, speak_drop=drop, missed_days=miss, alert=alert)
        self.rules = [
            ctrl.Rule(dec["none"] & drop["none"] & miss["few"], alert["none"]),
            # one warning sign on its own -> keep an eye on it
            ctrl.Rule(dec["some"], alert["watch"]),
            ctrl.Rule(drop["some+"], alert["watch"]),
            ctrl.Rule(miss["some+"], alert["watch"]),
            # a clear decline, or warning signs together -> suggest a follow-up visit
            ctrl.Rule(dec["large"], alert["visit"]),
            ctrl.Rule(dec["some+"] & drop["some+"], alert["visit"]),
            ctrl.Rule(drop["large"] & miss["some+"], alert["visit"]),
        ]
        self.system = ctrl.ControlSystem(self.rules)

    def __call__(self, decline, speak_drop, missed_days):
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["decline"] = float(np.clip(decline, 0, 3))
        sim.input["speak_drop"] = float(np.clip(speak_drop, 0, 80))
        sim.input["missed_days"] = float(np.clip(missed_days, 0, 7))
        sim.compute()
        return float(sim.output["alert"])

    @staticmethod
    def label(a):
        return "No action" if a < 40 else "Keep an eye on it" if a < 65 else "Suggest a follow-up visit"


class DifficultyController:
    """Keeps practice at roughly 80 % success: too easy -> harder, too hard -> easier."""
    LEVELS = {1: "single words", 2: "short phrases", 3: "full sentences"}

    def __init__(self):
        s = ctrl.Antecedent(np.linspace(0, 1, 101), "success")
        step = ctrl.Consequent(np.linspace(-1, 1, 101), "step")
        s["low"] = fuzz.trapmf(s.universe, [0, 0, 0.5, 0.7])
        s["ok"] = fuzz.trimf(s.universe, [0.6, 0.8, 0.95])
        s["high"] = fuzz.trapmf(s.universe, [0.85, 0.95, 1, 1])
        step["easier"] = fuzz.trimf(step.universe, [-1, -1, 0])
        step["same"] = fuzz.trimf(step.universe, [-0.5, 0, 0.5])
        step["harder"] = fuzz.trimf(step.universe, [0, 1, 1])
        self.vars = dict(success=s, step=step)
        self.rules = [ctrl.Rule(s["low"], step["easier"]), ctrl.Rule(s["ok"], step["same"]),
                      ctrl.Rule(s["high"], step["harder"])]
        self.system = ctrl.ControlSystem(self.rules)

    def __call__(self, success_rate, level):
        sim = ctrl.ControlSystemSimulation(self.system)
        sim.input["success"] = float(np.clip(success_rate, 0, 1))
        sim.compute()
        st = sim.output["step"]
        new = level + (1 if st > 0.33 else -1 if st < -0.33 else 0)
        return int(np.clip(new, 1, 3)), float(st)


def encouraging_message(history, baseline_n=3, easier=False, harder=False):
    """Patient view: only progress and encouragement, never the severity score.
    `history` is a list of dicts with keys speech_rate, pause_ratio, score (0-100, higher=better)."""
    n = len(history)
    if n == 0:
        return "Welcome! Read the sentence at your own pace. There is no wrong answer."
    if n <= baseline_n:
        return (f"Great start! Session {n} recorded. After {baseline_n} sessions we will show "
                "how your speech changes compared with YOUR OWN starting point.")
    base = history[:baseline_n]
    recent = history[-3:]                         # average of the last 3 sessions (less noisy)
    last = {k: np.mean([h[k] for h in recent]) for k in ("score", "speech_rate", "pause_ratio")}
    b_score = np.mean([h["score"] for h in base])
    b_rate = np.mean([h["speech_rate"] for h in base])
    b_pause = np.mean([h["pause_ratio"] for h in base])
    tail = (" Next time we will try slightly longer phrases — you are ready!" if harder else
            " Next time we will use a slightly easier exercise." if easier else "")
    if last["score"] < b_score - 5:      # a harder week: encourage, never list "improvements"
        return (f"Thank you for practising — {n} sessions so far. Some weeks are harder than others; "
                "a few minutes every day really helps." + tail)
    msgs = []
    if last["score"] > b_score + 2:
        msgs.append(f"your speech score is {last['score'] - b_score:.0f} points higher (out of 100)")
    if b_rate > 0 and last["speech_rate"] > b_rate * 1.03:
        msgs.append(f"you are speaking {100 * (last['speech_rate'] / b_rate - 1):.0f}% more smoothly")
    if last["pause_ratio"] < b_pause * 0.95:
        msgs.append("you are pausing less in the middle of sentences")
    if msgs:
        return "Well done! Compared with your first sessions, " + " and ".join(msgs) + f". {n} sessions so far — keep it up!" + tail
    return (f"Thank you for practising — {n} sessions so far! Every session helps your brain relearn." + tail)
