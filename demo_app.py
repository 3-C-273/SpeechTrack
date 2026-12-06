"""Gradio demo: what a patient sees vs what family / clinician see."""
import datetime as dt
import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from .fuzzy import FollowUpSystem, DifficultyController, encouraging_message, severity_band

BASELINE_N = 3      # first 3 sessions = the patient's own baseline
SESSION_N = 5       # one practice session = 5 short exercises; the session score is their mean,
                    # the same unit the MDC was estimated for
REC_KEYS = ("prob", "severity", "score", "slowness", "instability", "speech_rate", "pause_ratio", "duration_s")
EMERGENCY = ("**Not for emergencies.** If speech problems start suddenly, or come with face drooping, "
             "arm or leg weakness or confusion, call emergency services (999 in Hong Kong) at once. "
             "Do not wait for this app.")

TASKS = {
    "Read aloud": {
        1: ["apple", "water", "Sunday", "window"],
        2: ["a cup of tea", "good morning", "open the door", "my family"],
        3: ["The sun is shining and the birds are singing.",
            "I would like a glass of warm water, please.",
            "My grandson visits me every weekend."],
    },
    "Name the picture": {1: ["🍎", "🚗", "🐶", "☂️"], 2: ["🍎", "🚗", "🐶", "☂️"], 3: ["🍎", "🚗", "🐶", "☂️"]},
    "Repeat after me": {1: ["tea", "home", "bed"], 2: ["see you soon", "thank you very much"],
                        3: ["It is a lovely day to go for a walk."]},
    "Count 1 to 10": {1: ["1 2 3 4 5 6 7 8 9 10"], 2: ["1 2 3 4 5 6 7 8 9 10"], 3: ["1 2 3 4 5 6 7 8 9 10"]},
}
INSTRUCTIONS = {
    "Read aloud": "Read this out loud at your own pace:",
    "Name the picture": "Say the name of this picture:",
    "Repeat after me": "Listen to your helper say this, then say it back:",
    "Count 1 to 10": "Count slowly from 1 to 10:",
}


def _prompt(task, level, i=0):
    items = TASKS[task][level]
    return items[i % len(items)]


def _prompt_md(task, level, i=0):
    item = _prompt(task, level, i)
    size = "96px" if task == "Name the picture" else "34px"
    return (f"<div style='font-size:18px;color:#555'>{INSTRUCTIONS[task]}</div>"
            f"<div style='font-size:{size};font-weight:600;margin:12px 0'>{item}</div>"
            f"<div style='color:#888'>Today's level: {DifficultyController.LEVELS[level]}</div>")


# ---------------- weekly summary for the follow-up fuzzy system ----------------
def weekly_inputs(history, mdc=10.0):
    """Returns (decline in MDC units, decline in score points, % less speaking, missed days)."""
    if len(history) <= BASELINE_N:
        return 0.0, 0.0, 0.0, 0.0
    base = history[:BASELINE_N]
    last_day = max(h["day"] for h in history)
    week = [h for h in history if h["day"] > last_day - 7]
    b_score = np.mean([h["score"] for h in base])
    w_score = np.mean([h["score"] for h in week])
    decline_pts = max(0.0, b_score - w_score)
    decline = decline_pts / max(mdc, 1e-6)
    b_speak = np.mean([h["duration_s"] for h in base])      # speaking time per session
    w_speak = np.mean([h["duration_s"] for h in week])
    speak_drop = max(0.0, 100 * (b_speak - w_speak) / max(b_speak, 1e-6))
    missed = 7 - len({h["day"] for h in week})
    return decline, decline_pts, speak_drop, float(max(missed, 0))


# ---------------- recording quality gate ----------------
def quality_check(y, sr, r=None):
    """Return None if the recording is usable, else a friendly reason to record again.
    y: raw float waveform in [-1, 1] before any normalisation; r: SpeechTrack.assess output."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
    if y.size < 0.5 * sr:
        return "That recording was too short. Please press record, say the whole item, then stop."
    peak = float(np.max(np.abs(y)))
    if peak < 0.01:
        return "We could not hear you. Please hold the phone closer and speak a little louder."
    if np.mean(np.abs(y) >= 0.99) > 0.005:
        return "That was too loud for the microphone. Please hold the phone a little further away."
    frame = max(int(0.03 * sr), 1)
    n = y.size // frame
    rms = np.sqrt(np.mean(y[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    snr = 20 * np.log10(np.percentile(rms, 95) / max(np.percentile(rms, 10), 1e-6))
    if snr < 10:
        return "There is a lot of background noise. Please find a quieter room and try again."
    if r is not None:
        if not np.isfinite(r.get("duration_s", np.nan)) or r["duration_s"] < 0.5:
            return "We heard less than half a second of speech. Please say the whole item."
        vf = r.get("voiced_frac", np.nan)
        if not np.isfinite(vf) or vf < 0.03:
            return "We could not find a clear voice in that recording. Please try again."
    return None


# ---------------- practice sessions ----------------
def make_session(recs, day, task, level):
    """Average SESSION_N accepted recordings into one practice session (the unit the MDC refers to).
    Speaking time is the total over the session."""
    h = dict(day=int(day), task=task, level=int(level),
             **{k: float(np.nanmean([r[k] for r in recs])) for k in REC_KEYS})
    h["duration_s"] = float(np.nansum([r["duration_s"] for r in recs]))
    h["n_recordings"] = len(recs)
    h["live"] = True        # recorded in this app (not a TORGO demo history)
    return h


def add_recording(state, r, task, difficulty, session_n=SESSION_N):
    """Add one accepted recording. Returns (new_state, session_done, easier, harder).
    Scores, alerts and difficulty only change when a full session is complete."""
    hist, level = list(state["history"]), state["level"]
    pending = list(state.get("pending", [])) + [{k: r[k] for k in REC_KEYS}]
    new = dict(history=hist, level=level, idx=state["idx"] + 1, pending=pending)
    if len(pending) < session_n:
        return new, False, False, False
    day = (hist[-1]["day"] + 1) if hist else 1       # demo shortcut: each finished session = next day
    hist.append(make_session(pending, day, task, level))
    new_level = level
    if len(hist) > BASELINE_N:   # adapt difficulty after the baseline period
        base = np.mean([h["score"] for h in hist[:BASELINE_N]])
        success = np.mean([p["score"] >= base - 5 for p in pending])   # share of today's items "on target"
        new_level, _ = difficulty(success, level)
    new.update(history=hist, level=new_level, pending=[])
    return new, True, new_level < level, new_level > level


# ---------------- plots ----------------
def patient_plot(history):
    """Patient view: smoothed progress vs own start, floored at 0 (no discouraging dips),
    plus practice sessions per week."""
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.8), dpi=110, gridspec_kw=dict(width_ratios=[2, 1]))
    if len(history) > BASELINE_N:
        base = np.mean([h["score"] for h in history[:BASELINE_N]])
        rel = np.array([h["score"] - base for h in history])              # points above own start
        smooth = np.array([rel[max(0, i - 2):i + 1].mean() for i in range(len(rel))])
        smooth = np.maximum.accumulate(np.maximum(smooth, 0))   # best progress so far, never below start
        days = [h["day"] for h in history]
        ax[0].plot(days, smooth, color="#2e7d32", marker="o", lw=2)
        ax[0].fill_between(days, 0, smooth, color="#a5d6a7", alpha=.5)
        ax[0].set_ylim(bottom=0)
        ax[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax[0].set_ylabel("Points above your start")
        ax[0].set_xlabel("Day")
        ax[0].set_title("Your best progress so far", loc="left", fontsize=11)
    else:
        ax[0].text(.5, .5, f"Your progress chart appears\nafter {BASELINE_N} sessions",
                   ha="center", va="center", color="#666")
        ax[0].axis("off")
    weeks = {}
    for h in history:
        weeks[(h["day"] - 1) // 7 + 1] = weeks.get((h["day"] - 1) // 7 + 1, 0) + 1
    if weeks:
        ax[1].bar([f"W{w}" for w in weeks], list(weeks.values()), color="#81c784")
        ax[1].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    else:
        ax[1].axis("off")
    ax[1].set_title("Practice sessions", loc="left", fontsize=11)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def clinician_plot(history, mdc=10.0):
    fig, ax = plt.subplots(figsize=(6.5, 3), dpi=110)
    if history:
        days = [h["day"] for h in history]
        sev = [h["severity"] for h in history]
        for lo, hi, c in ((0, 30, "#e8f5e9"), (30, 50, "#fffde7"), (50, 70, "#fff3e0"), (70, 100, "#ffebee")):
            ax.axhspan(lo, hi, color=c, zorder=0)
        ax.plot(days, sev, marker="o", color="#1565c0", lw=2, zorder=2)
        if len(history) > BASELINE_N:
            b = np.mean(sev[:BASELINE_N])
            ax.axhspan(b - mdc, b + mdc, color="#90a4ae", alpha=.25, zorder=1)
            ax.axhline(b, ls="--", color="#555", lw=1)
            ax.text(days[0], b + mdc + 2, f"personal baseline ± MDC ({mdc:.0f} pts): normal day-to-day noise",
                    fontsize=8, color="#455a64")
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel("Severity (0-100)")
        ax.set_xlabel("Day")
        for y, t in ((15, "minimal"), (40, "mild"), (60, "moderate"), (85, "severe")):
            ax.text(1.01, y / 100, t, transform=ax.transAxes, fontsize=8, color="#666", va="center")
    ax.set_title("Severity trend (fuzzy logic output)", loc="left", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def clinician_card(history, followup, mdc=10.0):
    if not history:
        return "No recordings yet."
    last = history[-1]
    dec, dec_pts, drop, miss = weekly_inputs(history, mdc)
    a = followup(dec, drop, miss)
    label = FollowUpSystem.label(a)
    colour = "#2e7d32" if a < 40 else "#f9a825" if a < 65 else "#c62828"
    who = "Notify family first; copy the speech therapist if one is assigned." if a >= 65 else ""
    bar = int(last["severity"])
    calib = ("<div style='margin-top:8px;padding:6px 8px;background:#fff8e1;border-radius:6px;font-size:13px;color:#6d4c00'>"
             "⚠ Not calibrated for this microphone. The model was trained on lab recordings (TORGO), so on a new "
             "phone or computer the absolute score can be far off, even for healthy speakers. Use only the change "
             "against this person's own baseline (right).</div>") if last.get("live") else ""
    return f"""
<div style='display:flex;gap:16px;flex-wrap:wrap'>
 <div style='flex:1;min-width:220px;border:1px solid #ddd;border-radius:10px;padding:12px'>
  <div style='color:#666'>Latest severity</div>
  <div style='font-size:32px;font-weight:700'>{last['severity']:.0f}<span style='font-size:16px'> / 100</span></div>
  <div style='background:#eee;border-radius:6px;height:10px'><div style='width:{bar}%;background:#1565c0;height:10px;border-radius:6px'></div></div>
  <div style='margin-top:6px'>Band: <b>{severity_band(last['severity'])}</b> &nbsp;·&nbsp; NN probability {last['prob']:.2f}</div>
  <div style='color:#666;font-size:13px'>Slowness index {last['slowness']:.1f} · Voice instability {last['instability']:.1f} (SD from typical)</div>
  {calib}
 </div>
 <div style='flex:1;min-width:220px;border:2px solid {colour};border-radius:10px;padding:12px'>
  <div style='color:#666'>Follow-up check (fuzzy logic, vs own baseline)</div>
  <div style='font-size:22px;font-weight:700;color:{colour}'>{label}</div>
  <div style='font-size:13px;margin-top:6px'>Speech worse than baseline: <b>{dec_pts:.0f} pts</b> ({dec:.1f}× MDC{", within noise" if dec < 1 else ""})<br>
  Less speaking this week: <b>{drop:.0f}%</b><br>Missed practice days: <b>{miss:.0f}</b> / 7</div>
  <div style='font-size:13px;color:#666;margin-top:6px'>{who}</div>
 </div>
</div>"""


def _progress_md(k, n=SESSION_N):
    dots = "●" * k + "○" * (n - k)
    return (f"<div style='font-size:16px;color:#555'>Today's session: <b>{dots}</b> "
            f"({k} of {n} exercises)</div>")


STAGE_NOTE = (
    "<div style='padding:10px 12px;background:#fff8e1;border-left:4px solid #f0b400;border-radius:6px;"
    "font-size:14px;color:#4a3b00'><b>Development stage: research prototype.</b> The model was trained and tested "
    "on lab recordings (TORGO, EasyCall). It is not yet calibrated for personal phones or laptop microphones: on a new "
    "microphone the score can be far off, even for a healthy speaker. So live recording is switched off in this "
    "version. Use the two demo histories below, which were built from real recordings of a speaker the model never saw. "
    "Next step: calibrate on recordings from each phone, then switch live recording back on.</div>")


def build_app(speechtrack, demo_history=None, demo_scenarios=None, title="SpeechTrack", session_n=SESSION_N,
              live_input=False):
    """demo_scenarios: {button label: history list}. demo_history is kept for older notebooks.
    live_input=False (default): no microphone / upload, only the demo histories, plus a development-stage note.
    The model is not calibrated for new microphones yet (device shift), so live scores would be misleading.
    live_input=True switches the recorder back on (for development only)."""
    if demo_scenarios is None and demo_history:
        demo_scenarios = {"Load 4-week demo history": demo_history}
    demo_scenarios = demo_scenarios or {}
    followup, difficulty = FollowUpSystem(), DifficultyController()
    mdc = float(getattr(speechtrack, "mdc", 10.0))

    def outputs(state, message, task):
        hist = state["history"]
        return (state, message, patient_plot(hist), clinician_card(hist, followup, mdc),
                clinician_plot(hist, mdc), _prompt_md(task, state["level"], state["idx"]),
                _progress_md(len(state.get("pending", [])), session_n), None)   # None clears the recorder

    def submit(audio, task, state):
        if audio is None:
            return outputs(state, "Please record or upload your voice first.", task)
        sr, y = audio
        y = np.asarray(y).astype(np.float32)
        if np.abs(y).max() > 1.5:  # int16 from the microphone
            y = y / 32768.0
        reason = quality_check(y, sr)
        r = None if reason else speechtrack.assess(y, sr)
        reason = reason or quality_check(y, sr, r)
        if reason:   # not scored, not saved: just ask again
            return outputs(state, "🎙️ " + reason, task)
        state, done, easier, harder = add_recording(state, r, task, difficulty, session_n)
        if not done:
            k = len(state["pending"])
            msg = f"Thank you! Exercise {k} of {session_n} done today. Here is the next one."
        else:
            msg = ("✅ Today's practice session is complete. " +
                   encouraging_message(state["history"], BASELINE_N, easier=easier, harder=harder))
        return outputs(state, msg, task)

    def make_loader(history):
        def load_demo(state):
            hist = [dict(h) for h in history]
            state = dict(history=hist, level=2, idx=0, pending=[])
            return (state, encouraging_message(hist, BASELINE_N), patient_plot(hist),
                    clinician_card(hist, followup, mdc), clinician_plot(hist, mdc), _progress_md(0, session_n))
        return load_demo

    def change_task(task, state):
        return _prompt_md(task, state["level"], state["idx"])

    with gr.Blocks(title=title) as app:
        state = gr.State(dict(history=[], level=2, idx=0, pending=[]))
        gr.Markdown(f"# {title}\n### Daily home speech practice after stroke: "
                    "AI screening + fuzzy-logic tracking")
        if not live_input:
            gr.HTML(STAGE_NOTE)
        demo_btns = []
        if demo_scenarios:
            gr.Markdown("<span style='color:#666'>Demo histories are simulated from real held-out "
                        "TORGO recordings of a speaker the model never saw. Click one to load it.</span>")
            with gr.Row():
                demo_btns = [(gr.Button(label, size="sm"), hist) for label, hist in demo_scenarios.items()]
        with gr.Tab("Patient"):
            task = gr.Radio(list(TASKS), value="Read aloud", label="Today's exercise", visible=live_input)
            progress = gr.HTML(_progress_md(0, session_n), visible=live_input)
            prompt = gr.HTML(_prompt_md("Read aloud", 2), visible=live_input)
            audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Your voice", visible=live_input)
            btn = gr.Button("I'm done", variant="primary", visible=live_input)
            if not live_input:
                gr.Markdown("*Live recording is switched off in this prototype (see the note above). "
                            "Load a demo history to see what the patient sees.*")
            msg = gr.Markdown()
            pplot = gr.Plot(label="Your progress")
        with gr.Tab("Family & Clinician"):
            card = gr.HTML("No recordings yet.")
            cplot = gr.Plot()
            gr.Markdown("*Severity is shown only here, never to the patient. "
                        "Screening and tracking aid, not a diagnosis.*")
            gr.Markdown(EMERGENCY)
        with gr.Tab("How it works"):
            gr.Markdown(
                "1. **Microphone** records a short exercise (read aloud, picture naming, repeat, counting). "
                + ("" if live_input else "*Switched off in this prototype until the model is calibrated for "
                   "personal microphones; the demo histories use real TORGO recordings instead.*")
                + "\n"
                "2. **Acoustic features** (44): speaking rate, pauses, pitch, loudness, voice quality, articulation.\n"
                "3. **Particle Swarm Optimisation** (Tutorial 5, binary feature selection by thresholding "
                "continuous particle positions) picked the most useful features during training.\n"
                "4. **Neural network** (Tutorial 1, main algorithm) gives the probability of dysarthric speech.\n"
                "5. **Fuzzy logic** (Tutorial 2) turns it into a severity score, adapts exercise difficulty "
                "(~80% success) and suggests a follow-up visit when speech declines vs the patient's own "
                "baseline by more than the minimal detectable change (MDC, measured on TORGO), "
                "speaking time drops or practice is missed.\n"
                f"6. **Session = {session_n} exercises.** Each recording is first checked for quality "
                "(too short, too quiet, clipped, noisy or no voice → please record again, nothing is scored). "
                f"Scores, alerts and difficulty update once per completed session (mean of {session_n} recordings), "
                "the same unit the MDC was measured for. In this demo each finished session counts as the next day.\n"
                "7. **Design note:** a fixed weekly assessment set (same items every time) would separate measuring "
                "from adaptive training; this prototype scores the adaptive exercises themselves (future work).\n\n"
                + EMERGENCY)
        for b, hist in demo_btns:
            b.click(make_loader(hist), state, [state, msg, pplot, card, cplot, progress])
        task.change(change_task, [task, state], prompt)
        btn.click(submit, [audio, task, state], [state, msg, pplot, card, cplot, prompt, progress, audio])
    return app
