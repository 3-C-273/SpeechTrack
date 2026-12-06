"""Index the TORGO corpus (University of Toronto) into a table of recordings.

Expected layout after extracting F.tar.bz2, FC.tar.bz2, M.tar.bz2, MC.tar.bz2:
    <root>/F/F01/Session1/wav_arrayMic/0001.wav
    <root>/F/F01/Session1/prompts/0001.txt
Speaker IDs with a "C" (FC01, MC02 ...) are healthy controls; others have dysarthria.
"""
import os
import re
import random
import pandas as pd

SPEAKER_RE = re.compile(r"^(F|M)(C?)(\d\d)$")

# Severity of each dysarthric TORGO speaker as reported in the dysarthria
# literature that uses TORGO (approximate; check against the TORGO paper before citing).
TORGO_SEVERITY = {
    "F01": "severe", "M01": "severe", "M02": "severe", "M04": "severe",
    "M05": "moderate-severe", "F03": "mild", "F04": "mild", "M03": "mild",
}
SEVERITY_SCORE = {"none": 0, "mild": 1, "moderate": 2, "moderate-severe": 2.5, "severe": 3}


def task_of(prompt: str) -> str:
    """Map a TORGO prompt to one of the home-practice task types."""
    p = (prompt or "").strip().lower()
    if not p or p in {"xxx"}:
        return "other"
    if p.endswith(".jpg") or "images/" in p:
        return "picture"            # picture description ~ picture naming task
    if re.fullmatch(r"([ptk]a[\s-]*)+", p) or "pataka" in p.replace(" ", ""):
        return "ddk"                # repeated syllables (diadochokinesis)
    if len(p.split()) == 1:
        return "word"
    return "sentence"               # read aloud


def index_torgo(root, mics=("wav_arrayMic",), max_per_speaker=None, seed=0):
    """Return a DataFrame with one row per recording.

    Only the array microphone is used by default. In TORGO one speaker (M05) has a
    session recorded with the head-mounted microphone only; mixing microphones would let
    the model recognise that speaker by the microphone instead of by the speech.
    """
    rows = []
    for dirpath, dirnames, _ in os.walk(root):
        spk = os.path.basename(dirpath)
        m = SPEAKER_RE.match(spk)
        if not m:
            continue
        sex, ctrl = m.group(1), m.group(2) == "C"
        for sess in sorted(d for d in os.listdir(dirpath) if d.lower().startswith("session")):
            sdir = os.path.join(dirpath, sess)
            mic = next((mm for mm in mics if os.path.isdir(os.path.join(sdir, mm))), None)
            if mic is None:
                continue
            for f in sorted(os.listdir(os.path.join(sdir, mic))):
                if not f.lower().endswith(".wav"):
                    continue
                stem = os.path.splitext(f)[0]
                ptxt = os.path.join(sdir, "prompts", stem + ".txt")
                prompt = ""
                if os.path.exists(ptxt):
                    with open(ptxt, encoding="utf-8", errors="ignore") as fh:
                        prompt = fh.read().strip()
                rows.append(dict(path=os.path.join(sdir, mic, f), speaker=spk, sex=sex,
                                 label=0 if ctrl else 1, session=sess, mic=mic,
                                 prompt=prompt, task=task_of(prompt),
                                 severity="none" if ctrl else TORGO_SEVERITY.get(spk, "unknown")))
        dirnames[:] = []  # do not descend into the speaker folder again
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No TORGO speakers found under {root}")
    df = df[df.task != "other"].reset_index(drop=True)
    if max_per_speaker:
        rng = random.Random(seed)
        keep = []
        for _, g in df.groupby("speaker"):
            idx = list(g.index)
            rng.shuffle(idx)
            keep += idx[:max_per_speaker]
        df = df.loc[sorted(keep)].reset_index(drop=True)
    return df


MIN_DURATION_S = 0.5


def clean_recordings(df, min_duration=MIN_DURATION_S):
    """Keep recordings measured under the same conditions:
    array microphone only, at least `min_duration` seconds of speech after trimming,
    and no diadochokinesis (DDK) items (TORGO has only 4, all from patients, so they
    would act as a label shortcut). Returns (clean DataFrame, dict of removed counts)."""
    keep = df.index == df.index
    removed = {}
    if "mic" in df:
        bad = df.mic != "wav_arrayMic"
        removed["head-mounted microphone"] = int((keep & bad).sum()); keep &= ~bad
    if "duration_s" in df:
        bad = ~(df.duration_s >= min_duration)
        removed[f"shorter than {min_duration} s"] = int((keep & bad).sum()); keep &= ~bad
    if "task" in df:
        bad = df.task == "ddk"
        removed["DDK items"] = int((keep & bad).sum()); keep &= ~bad
    return df[keep].reset_index(drop=True), removed


def summary(df):
    return (df.groupby(["speaker", "label", "severity"]).size()
              .rename("recordings").reset_index().sort_values(["label", "speaker"]))
