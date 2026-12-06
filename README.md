# SpeechTrack

AI-based motor speech screening and home rehabilitation tracking for people after stroke.
BME6145 (CityU) final project.

| Module | Course algorithm | Role |
| --- | --- | --- |
| `features.py` | – | ~44 acoustic features: speaking rate, pauses, pitch, loudness, voice quality, articulation (MFCC, formants) |
| `pso.py` | Particle swarm optimisation (Tutorial 5) | PSO-based binary feature selection (thresholded continuous positions) picks ~20 of 44 features |
| `model.py` | **Neural network (Tutorial 1), main algorithm** | MLP (8 hidden neurons, dropout 0.5); logistic-regression baseline; leave-one-speaker-out evaluation; minimal detectable change (MDC95) |
| `fuzzy.py` | Fuzzy logic (Tutorial 2) | Severity 0-100, follow-up alert (decline vs own baseline in MDC units, less speaking, missed practice), adaptive difficulty (~80 % success) |
| `demo_app.py` | – | Gradio app: patient view (encouragement only) and family/clinician view, shown with two demo histories. Live recording (5 recordings = 1 session, quality check) is built but off by default (`live_input=False`) until the model is calibrated for personal microphones |

## Run
**Development stage:** research prototype. The model is trained on lab recordings and is not yet calibrated for
personal phones or laptop microphones (a healthy speaker can score "severe" on a new microphone), so the app shows
two demo histories and live recording is switched off.

* **See the results:** open `SpeechTrack.ipynb` here on GitHub. It was run in full in Google Colab, so every
  table, figure and the app launch are already shown.
* **Run it yourself (10-15 min):** download `speechtrack_code.zip` from this repository (the code plus cached
  features in `work/`), open `SpeechTrack.ipynb` in Google Colab, upload the zip in the left *Files* panel and choose
  *Runtime → Run all*. Without the zip the notebook downloads TORGO (about 3 GB), extracts features, re-runs nested
  PSO (~1 h) and skips the EasyCall section.

Data: the TORGO database (University of Toronto), free for research.

## Results (leave-one-speaker-out, 15 speakers, 2,538 recordings)
Recordings: array microphone only, at least 0.5 s, no DDK items (`data.clean_recordings`).
PSO rows use **nested** PSO: for every test speaker, feature selection is re-run on the other 14 speakers only
(`pso.nested_pso`; result cached in `work/nested_pso.json`, set `RECOMPUTE_NESTED = True` to redo it, ~1 h on Colab).

| Model | Features | Recording balanced acc. | Recording AUC | Speakers correct | Speaker AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (baseline) | all 44 | 0.65 | 0.70 | 10/15 | 0.77 |
| Logistic regression (baseline) | PSO ~20, nested | 0.66 | 0.71 | 11/15 | 0.79 |
| Neural network (main) | all 44 | 0.67 | 0.72 | 10/15 | 0.80 |
| Neural network (main) | PSO ~20, nested | 0.67 | 0.71 | 12/15 | 0.79 |

All 7 healthy and all 5 moderate-to-severe speakers correct; all 3 mild speakers missed.
Leakage check: if PSO is run on all speakers before LOSO, speaker AUC is inflated to 0.89 (NN), so it is not reported.
Fuzzy severity vs clinical rating: Spearman ρ = 0.66 (p = 0.008); NN probability alone ρ = 0.67, so the fuzzy layer
adds interpretability and decisions, not ranking accuracy. Exploratory MDC95 of a 5-recording session (random within-speaker subsets) = 19 points.

### Second dataset: EasyCall (Italian, 24 healthy + 31 dysarthric speakers)
Features extracted with `EasyCall_extract.ipynb` (200 recordings per speaker, shipped as `work/easycall_features.csv`);
never mixed with TORGO. Notebook section 11b.

| Test | Speakers correct | Speaker AUC | Mild (severity class 1) detected | Fuzzy severity vs severity class (54 rated speakers) |
| --- | --- | --- | --- | --- |
| EasyCall leave-one-speaker-out (NN, TORGO-chosen PSO features) | 46/55 | 0.92 | 10/16 | ρ = 0.78 |
| TORGO model, frozen, on EasyCall | 37/55 | 0.68 | 13/16 | ρ = 0.35 |

The pipeline replicates on a larger, independent population, but a model does not transfer across language,
microphone and etiology without recalibration.

Screening and tracking aid only, not a diagnostic device. Not for emergencies: sudden new speech problems need emergency care (999 in Hong Kong).
