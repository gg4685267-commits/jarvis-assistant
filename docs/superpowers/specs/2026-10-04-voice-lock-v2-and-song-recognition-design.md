# Voice lock v2, calibration suite, and song recognition: design

Date: 2026-10-04 · Branch: `recover/uncommitted-work` · Status: awaiting Gautam's review

## 1. What Gautam asked for

In his own words, condensed:

1. **Redesign the voice activation lock.** It must recognise him even under fever, a cold, hoarseness, nasal congestion, physical strain or fatigue. Verification confidence must stay above 95%.
2. **Apply his two pasted engineering briefs:**
   - A *biometric voice engine* that de-emphasises F0, jitter and shimmer and weighs the formants F1–F3. It masks throat raspiness, and falls back to a "structural resonance vector" when the acoustic match drops.
   - An *elite voice-lock brief*:
     - a background de-noising stack (watch ticks, hum, transients);
     - F1–F4 plus LPC formant tracking;
     - cadence and accent matching;
     - GMM-UBM and SVM multi-layer verification with a 99.8% bar.
3. **Enrollment script:** read end to end, ending with the passage he supplied (section 4.3).
4. **Ignore other voices:** when another voice is present, focus on Gautam and ignore the background. He mentioned "GPT new voice" (see 3.8).
5. **More calibration.** Calibration should be thorough.
6. **More packages**, with heavy things kept on the **D: drive**.
7. **A song recogniser.** It works out which song he is randomly singing and plays that track on YouTube **without asking permission**.

His answers to direct questions on 2026-10-04:

| Question | Answer |
|---|---|
| Song trigger | **Always listening** |
| Recognisers | **Lyrics via local Whisper + Shazam + ACRCloud humming** (all three) |
| Player | **YouTube** (auto-play) |
| Enrollment recordings | **Keep them on D:** |

## 2. Current state (verified 2026-10-04)

- `voice/speaker.py` runs SpeechBrain ECAPA with one mean voiceprint in `data/voiceprint.json`. The file has 5 phrases and a threshold of **0.697** (leave-one-out minimum minus 0.10, floor 0.40).
  - Only the mean vector is stored. No audio is kept, so a sick-voice profile needs one fresh enrollment.
- The face fallback (`perception/face.py`) is enrolled.
- Test mode runs until 2026-10-07, so both locks are switched off for now. This design does not change that date.
- `voice/runtime.py` behaviour:
  - The wake pass transcribes **every** utterance locally with faster-whisper.
  - Non-wake utterances are dropped at `_transcribe` (`result.woke` false). Their transcript is already in `WakeResult.transcript`.
  - The voice lock runs **after** wake detection, on the same audio.
- `fastpath/media.py` "play X" opens a YouTube or Spotify **search page**. Nothing auto-plays today.
- `calibration/` already has a staged onboarding engine with a `VoiceStage`. Its `trigger_mode` finding exists, but `main.py` never reads it.
- No OpenAI key is configured (`.env` and the user environment both lack `OPENAI_API_KEY`). JARVIS runs on local Whisper only. Models live in `D:\jarvis-stack\whisper` (tiny, base, large-v3-turbo).
- Disk: C: is 93% full (19 GB free). D: has 95 GB free and already holds `D:\jarvis-stack` (whisper, kokoro, llama.cpp, cuda, venvs).
- Python 3.12.10 system install: torch 2.8.0+cpu, torchaudio 2.8.0, speechbrain, scikit-learn, scipy, faster-whisper, sounddevice, soundfile, aiohttp and comtypes are present.
  - librosa, yt-dlp, shazamio, parselmouth, pycaw and noisereduce are **absent**.
  - DeepFilterNet **cannot install**: no cp312 Windows wheel, and building it needs Rust.

## 3. Where this design follows the briefs, and where it deliberately does not

Each deviation below is there because following the brief literally would make the lock **less** secure or **less** reliable. Gautam can overrule any of them.

1. **"Zero-error", "unbreachable", "99.8%".** No biometric system can be error-free. Every threshold trades false accepts against false rejects. The numbers become two **measured** targets, and both are reported every time the profile is built:
   - **Security:** at least **99.8% of impostor trials rejected** (FAR ≤ 0.2%). The trials are real other voices from LibriSpeech (section 4.6).
   - **Robustness:** at least **95% of Gautam's held-out sick-voice clips accepted** with calibrated confidence ≥ 0.95. This covers simulated sick clips and any real recordings he makes in each state.
   - If both cannot be met at once, **security wins**: false rejects already fall through to the face check, but a false accept has no backstop.
2. **MATLAB.** It is not installed and not needed. scikit-learn's `GaussianMixture` and `SVC` are the same mathematics: GMM-UBM with MAP adaptation, and an SVM with Platt scaling. Everything stays in the one Python process.
3. **"Formants are immutable skull and sinus structure".** This is only partly true. F1 and F2 move with every vowel, because that is how vowels differ. The speaker-specific parts are the long-term formant distribution and vocal-tract length, carried mostly by F3/F4 spacing.
   - Formants alone are a **weak** identifier: many people of similar build share them.
   - Making them the *primary* key would let strangers in. So the structural vector is a second layer, used exactly as brief 1 rule 4 says: "if the acoustic match drops … confirm with structural resonance".
4. **F0, jitter, shimmer.** These are excluded from identity scoring, as both briefs ask. They are still measured, but only to label the voice's *condition* (normal, hoarse, congested, strained). That label is logged, shown on the island, and used to pick the sick-voice voiceprint first.
5. **"Unlock only if BOTH structure and cadence clear the bar."** A hard AND would lock Gautam out precisely when he is ill, because illness and fatigue change cadence first. The layers are instead **fused** into one calibrated probability by the SVM. Cadence carries little weight because it is a weak signal on free-form commands.
6. **The pasted `InsaneVoiceProcessor` code** is not used as written:
   - HDEMUCS is a *music* separator (vocals vs drums and bass) at 44.1 kHz. It takes seconds per clip on this CPU, which is not zero-latency.
   - The code calls `get_model()` wrongly; it returns a model, not a tuple.
   - An 80 Hz high-pass removes rumble, not watch ticks. Ticks are high-frequency clicks.
   - LPC over a whole clip yields one averaged spectrum, so its formants are meaningless. LPC must run frame-wise on voiced frames, with bandwidth filtering.

   Its *intent* is implemented properly in 4.2 and 4.4.
7. **"Dynamic noise-masking for throat raspiness".** Raspiness is aperiodic noise from the vocal folds. It is handled two ways:
   - the cold voiceprint is trained on rasp-augmented audio, which is the robust way;
   - harmonic emphasis is applied before formant tracking only, where it makes Praat's tracking more accurate.

   The ECAPA input is not altered: masking it would also mask the differences between speakers.
8. **"GPT new voice" to ignore background voices.** No cloud model can know which voice is Gautam's: only his voiceprint knows that. Background-voice rejection is therefore done **locally** by owner focus (4.5), before any transcription. It works with local Whisper today. If an OpenAI key is added later, the gated audio is what gets sent.

## 4. Design

### 4.0 Packages and data on D:

- New Python packages go to `D:\jarvis-stack\pylib`. They are installed with `pip install --target … --no-deps`, one explicit list, so already-installed numpy, aiohttp and similar are not duplicated.
- A `jarvis-stack.pth` file in the system site-packages appends that directory to `sys.path`. System packages still win any name clash.
- The pip cache moves to `D:\jarvis-stack\pip-cache`.
- New packages (all verified to resolve as cp312 win_amd64 or pure-Python wheels on 2026-10-04):

| Package | Why |
|---|---|
| praat-parselmouth 0.4.7 | Praat formant (Burg), pitch, jitter, shimmer and HNR: the reference tool for voice measurement |
| noisereduce 3.0.3 | Spectral-gating denoise for stationary noise (fan, AC) |
| yt-dlp 2026.8.19 | Song query to exact YouTube video id, so playback starts |
| shazamio 0.8.1 + shazamio_core 1.1.2, aiofiles, aiohttp-retry, dataclass-factory, pydub | Shazam recognition |
| pycaw | Is the PC already playing audio? Guards the passive song loop |

- Data on D:, all local and never uploaded:
  - `D:\jarvis-stack\voice\enroll\<state>\NN.wav`: Gautam's recordings.
  - `D:\jarvis-stack\voice\models\`: the UBM, his adapted GMM, the SVM, and the fusion calibration.
  - `D:\jarvis-stack\corpora\librispeech-test-clean\`: the impostor corpus (about 346 MB from openslr.org, 40 speakers).
- `data/voiceprint.json` stays in the repo's `data/` (gitignored) and moves to format v2 (4.4). A v1 file keeps loading and working.

### 4.1 Enrollment script (`voice/enroll.py`, rewritten; same command)

**Required: healthy state.**
- Gautam reads Gautam's passage one sentence at a time, so each sentence becomes a separate clip. Separate clips are needed for leave-one-out scoring:

  > The quick brown fox jumps over the lazy dog. Sphinx of black quartz, judge my vow. I am calibrating this system across multiple vocal states: healthy, fatigued, congested, and strained. Analyze the geometry of my vocal tract. Recognize my unique acoustic signature regardless of temporary physical illness, fever, or inflammation. Secure this profile now.

- He then reads the 5 existing command phrases. These are natural command speech, so the voiceprint learns how he talks *to JARVIS*.
- He then sings about 10 s of any song, which becomes the singing voiceprint.

**Optional, recommended: acted states.**
- He reads the same passage again three more times: *fatigued* (low and slow), *congested* (pinch the nose lightly), and *strained* (pushed, tense).
- Real recordings of his own altered voice beat any simulation. Each state can be skipped, or added later with `--state congested`.

**Commands:**
- `--rebuild` re-derives every model from the saved WAVs without re-recording.
- `--forget` deletes the voiceprint and models, then asks whether to also delete the recordings.

### 4.2 Front-end clean-up (`voice/frontend.py`)

These stages run in order on 16 kHz mono float32:

1. **Rumble:** a 4th-order Butterworth high-pass at 70 Hz.
2. **Mains hum:** IIR notches at 50 Hz and its harmonics up to 400 Hz (India is on 50 Hz mains).
3. **Clicks and ticks:** a transient detector compares short-time (2 ms) energy against its 50 ms local median. Samples more than 12 dB above it are replaced by interpolation. This catches watch ticks, keyboard clacks and mouse clicks without touching plosives, which rise slower and last longer.
4. **Stationary noise:** noisereduce spectral gating. The noise profile comes from the calibration noise floor (4.7, step 1), with a fallback to the quietest 10% of frames in the clip.

All stages are deterministic numpy and scipy. The latency target is ≤ 15 ms for a 5 s clip, and it will be measured. The output feeds both the verifier and the transcriber.

### 4.3 Vocal analysis and sick-voice simulation (`voice/vocal_profile.py`, `voice/augment.py`)

**`vocal_profile.analyze(clip)` returns a `VocalSignature`.**
- From voiced frames only (Praat pitch > 0):
  - per-frame F1–F4 (Praat Burg, max formant 5000 Hz, 5 formants), keeping formants with bandwidth < 400 Hz;
  - their medians and spreads;
  - **vocal-tract length** from formant dispersion (ΔF = mean spacing of F1–F4; VTL ≈ c / (2·ΔF));
  - 20 LPC-cepstral coefficients.
- Also, as **condition indicators only**: F0 median and range, local jitter, local shimmer, HNR, and a nasal ratio (energy at 200–300 Hz vs 300–2500 Hz during voiced frames).
- The function is pure. Tests run it on synthetic vowels whose formants are known.

**`augment.simulate(clip, state, severity)`**
- States:
  - **hoarse:** cycle-to-cycle amplitude and period perturbation (jitter about 2%, shimmer about 10%) via a time-varying gain and micro time-warp, plus aspiration noise shaped to 2–6 kHz at −20 to −10 dB SNR;
  - **congested:** hyponasality, meaning an attenuated 200–300 Hz nasal murmur, a damped anti-resonance region and a gentle 3 kHz+ shelf cut;
  - **strained:** spectral-tilt flattening (+3 dB/oct above 1 kHz), soft compression, and a slight F0 raise by PSOLA, which leaves formants in place;
  - **fatigued:** −2 dB tilt, a 0.5–1 semitone F0 drop, and a 5% slower tempo by WSOLA;
  - **cold:** hoarse + congested combined.
- **The identity guard:** after each variant, F1–F3 medians are re-measured. A variant whose formants drifted more than 8% from the source is **discarded**, because it no longer sounds like him, only like illness.

### 4.4 Multi-layer verification (`voice/speaker.py` extended, `voice/structural.py`, `voice/fusion.py`)

**Layer 1: ECAPA (acoustic).**
- Every utterance is embedded once. Its score is compared against the centroids:
  - `normal` (healthy clips);
  - `unwell` (real acted states plus simulated variants);
  - `singing`;
  - `recent`, a rolling set of the last 20 accepted embeddings, learned only from accepts scoring ≥ threshold + 0.10.
- s1 is the max cosine across these. The winning centroid tells you the condition.

**Layer 2: structural resonance.**
- The **UBM** is a 64-component diagonal GMM over per-frame [LPCC(20) + ΔLPCC + F1–F4 normalised], trained once on the LibriSpeech frames.
- Gautam's GMM is a **MAP-adapted** (means only, relevance factor 16) copy, built from all his clips including variants.
- s2 = average per-frame log-likelihood ratio (Gautam GMM vs UBM). A second term, s_vtl, is the z-distance of the utterance's VTL estimate from his enrolled VTL.

**Layer 3: cadence.**
- From Whisper word timestamps, which are already produced: words per second, mean and SD of inter-word pauses, and the fraction of pauses over 300 ms.
- s3 = negative Mahalanobis distance to his enrolled stats, clipped. Text-independent and **low weight**.

**Fusion.**
- An RBF `SVC(probability=True)` takes [s1, s2, s_vtl, s3].
  - Training positives: Gautam's clips and variants.
  - Training negatives: LibriSpeech utterances, held out from UBM training.
- Platt scaling turns its output into a **calibrated probability p**. That p is the "confidence %".

**The cascade.** This keeps the common path at about 160 ms and follows brief 1 rule 4.
1. If s1 ≥ T_fast (the fused model's FAR-0.2% point, expressed in s1 alone; at least the v1 threshold), **accept** immediately. This is the normal healthy voice.
2. If s1 < T_floor (0.30), **reject** immediately. That's a different person, with no layer 2.
3. In between, the grey zone: compute layers 2 and 3, then fuse. **Accept iff p ≥ P_accept**, where P_accept is chosen at FAR ≤ 0.2% on held-out impostors.

**What `Verdict` gains:** `confidence` (p, or 1.0 or 0.0 on the fast paths), `condition` ("normal", "unwell", "singing"), `layer` ("fast", "structural", "floor"), and `focus` (4.5).

**Persistence.**
- `voiceprint.json` v2 holds centroids, thresholds, the VTL and cadence stats, model file paths on D:, and the last calibration report.
- If the D: models are missing, the lock runs layer 1 only with the v1 rule and logs it loudly. It never falls open.

### 4.5 Owner focus: ignoring other voices (`voice/focus.py`)

Owner focus runs **after** the wake word fires. Room conversation that never addresses JARVIS is never embedded, which keeps the existing privacy rule.

1. Split the utterance into 1.5 s windows with a 0.5 s hop, and embed the windows in **one ECAPA batch**.
2. Keep the windows whose cosine to any owner centroid is ≥ T_focus (T_fast − 0.15). Mute the rest with 30 ms fades.
3. Decide from what survives:
   - Nothing muted: unchanged, with no extra cost beyond the batch.
   - Some windows muted and more than 30% kept: **re-transcribe the gated audio**, so the command contains only his words, then verify on the gated audio.
   - 30% or less kept: treat it as not him, the same as a lock reject (the face fallback still applies).
4. Measured budget: ≤ 400 ms for a 6 s utterance on this CPU. If the measurement exceeds that, focus runs only when the whole-utterance s1 lands in the grey zone, which is the mixed-voice signature.

With the locks off (test mode), focus still runs whenever a voiceprint exists. It cleans transcripts without gating anything.

### 4.6 Impostor corpus and the measured report (`voice/calibrate_lock.py`)

- `--fetch-corpus` downloads LibriSpeech test-clean to D: once and checks its size and the archive's integrity.
- Split by **speaker**: 20 speakers train the UBM and SVM negatives, and 20 held-out speakers measure FAR. No speaker appears in both halves.
- Gautam's clips are split the same way: training clips, plus held-out clips from each state, real and simulated.
- **The report** goes to `data/voice_calibration.json` and is printed:
  - impostor rejection % (target ≥ 99.8%);
  - sick-voice acceptance % at p ≥ 0.95 (target ≥ 95%), broken down by state;
  - acted-state acceptance %, if recorded;
  - per-layer latency;
  - the chosen thresholds.
- Targets that are missed print **MISSED** with the number. They are never rounded up.
- **Honest limit, printed with the report:** LibriSpeech speakers are mostly American audiobook readers. Family members share vocal-tract traits and are the realistic impostors, and they are **not** in this measurement. A later option is to record a family member as a known negative.

### 4.7 Calibration suite (`voice/calibrate.py`, `python -m jarvis.voice.calibrate [--only STEP]`)

1. **Noise floor:** 5 s of silence. This gives the RMS floor and the noise spectrum, which feeds the front-end noise profile, the VAD energy threshold and the clap `min_rms` (= max(0.02, 8× floor)).
2. **Mic level:** read the first sentence. Peak and RMS are measured, with warnings for clipping (peak > 0.98) or a quiet input (speech RMS < 6× floor).
3. **Claps:** do three double claps. This fits the clap `min_rms` and the gap window to his real claps (measured gap ± 40%, clamped to 0.10–0.9 s).
4. **Voice:** the enrollment from 4.1.
5. **Singing:** reuses the enrollment song. It fits the singing detector threshold midway between his speech clips' singing score and his song's.
6. **Lock build and report:** sections 4.4 and 4.6.

`main.py` reads `data/voice_calibration.json` at startup. That covers the clap params, the VAD threshold, the singing threshold and **`trigger_mode`**, which the calibration engine's `VoiceStage` already collects but nothing reads today. Missing or corrupt calibration means today's defaults, with a log line.

### 4.8 Song recognition (`src/jarvis/music/`)

**`singing.py`: SingingDetector, passive and always listening.**
- Hook: in `VoiceLoop._transcribe`, when `result.woke` is false, the audio and the **already-computed** `result.transcript` are offered to `on_ambient(audio, transcript)`. That costs no extra transcription.
- Features, from the Praat pitch track:
  - voiced ratio;
  - **held-note ratio** (frames within ±50 cents of a note held for 150 ms or more);
  - melodic range in semitones;
  - the pitch-change rate.
- Speech glides; singing holds and steps. Each segment gets a singing score.
- It fires when **at least 8 s of singing accumulates within a 20 s window**. The accumulated clip, up to 15 s, goes to recognition.

**Guards, all required:**
- PC already playing audio: pycaw peak meter > 0.01, or JARVIS mid-speech. Then no detection, so a played song can never trigger itself.
- A 10-minute cooldown after any auto-play.
- With the voice lock on, the singer must match his voiceprint (the `singing` centroid exists for this). The cloud recognisers are only ever called after the local detector fires.
- `JARVIS_SONG_LISTEN=0` turns it off, as does the spoken "stop listening for songs" (and "start listening for songs").

**`recognize.py`:** three recognisers run in parallel. The first confident match wins, with a 12 s total deadline.
1. **Lyrics:**
   - Re-transcribe the clip with large-v3-turbo from D:, which is better on sung words than the wake model.
   - At 4 or more content words, run yt-dlp `ytsearch5:"<lyrics>"`.
   - Pick the first result that is not a lyric compilation or reaction video, ranked by title and channel ("Official", "VEVO", "- Topic").
   - Confidence = word count and search agreement.
2. **Shazam** (shazamio): fingerprint the WAV bytes. This matches when a real recording is audible, for example when he sings along to the TV. Its matches take priority.
3. **ACRCloud humming:** a signed HTTP POST to `identify` with `data_type=audio`. It needs `ACR_HOST`, `ACR_ACCESS_KEY` and `ACR_ACCESS_SECRET` in `.env`, and is skipped silently without them. Accepted when score ≥ 70.

**`play.py`:**
- yt-dlp resolves "artist - title" (or the lyric hit) to a video id, then opens `https://www.youtube.com/watch?v=<id>` in the default browser. Watch pages auto-play. There is **no confirmation**, as Gautam chose.
- The island pops `song`: "Heard you singing · Playing <title> — <artist>". JARVIS says "Playing <title>, boss."
- The match, the recogniser that won, and its confidence are logged to `logs/audit.log`.

**On command:** "Jarvis, what song is this?", "which song is this" or "find this song" records 10 s and runs the same chain, with no singing gate. This is where Shazam mostly earns its place.

### 4.9 Wiring and switches

- `main.py`:
  - builds the front-end, focus, lock v2 and the song listener;
  - reads the calibration;
  - adds `JARVIS_SONG_LISTEN` and `JARVIS_VOICE_FOCUS` (both default on).
- `fastpath/intents.py` adds a `song_id` intent for the command phrasings.
- `Island.jsx`: POP_INTENTS gains `song`. The dist bundle is rebuilt.
- `scripts/start_jarvis.ps1`: the "enroll" step becomes "calibrate" if no v2 calibration exists. The test-mode script is unchanged.

## 5. Testing

- **Unit tests use synthetic audio**, with no mic, network or D: corpus:
  - glottal-pulse trains through known formant filters, to check formant tracking, VTL and the 8% identity guard;
  - pure tones with held steps vs gliding chirps, for the singing detector;
  - injected clicks and 50 Hz hum, for the front-end;
  - fake embedders, for focus gating and cascade logic;
  - fakes for yt-dlp, Shazam and ACRCloud.
- **Back-compat:** a v1 `voiceprint.json` still loads and verifies identically.
- **Safety pins:**
  - a missing model never makes the lock open;
  - ACRCloud and Shazam are never called before the singing detector fires;
  - no detection happens while audio is playing;
  - the cooldown holds.
- **Full suite** after each part. The baseline must stay green.
- **Hardware-marked tests** (deselected by default): real mic noise floor, real ECAPA latency, and real focus latency.
- **Honest limit:** acceptance on his real voice, real sickness, real claps and real singing can only be measured when he runs `python -m jarvis.voice.calibrate`.

## 6. Build order

| Step | What |
|---|---|
| 0 | Packages to D:, plus the corpus fetch |
| 1 | Front-end |
| 2 | Vocal profile and augmentation |
| 3 | Lock v2 (layers, fusion, cascade, v2 store) |
| 4 | Focus |
| 5 | Calibration suite and `main.py` reading it |
| 6 | Song recognition and auto-play |
| 7 | Island and scripts |
| 8 | Full suite, then memory update |

Steps 1–4 come before 6 because the singing guard uses the lock's `singing` centroid.


## 7. Addendum: Gautam's MATLAB engine, calibration protocol, stream code and package list (same day)

Gautam pasted four more items: a MATLAB `biometric_voice_lock.m`, a three-phase calibration protocol, a 48 kHz raw-stream snippet, and a list of "advanced packages". Each one was checked on this machine on 2026-10-04.

### 7.1 Packages: adopted

All of these go to `D:\jarvis-stack\pylib` unless they are already installed.

| Package | Status here | Where it is used |
|---|---|---|
| **pyrnnoise 0.4.5** (Xiph RNNoise) | wheel resolves (pulls audiolab, soxr) | Front-end stage 4: real-time neural denoise in 10 ms frames at 48 kHz. Replaces noisereduce as the primary denoiser. noisereduce stays for offline clean-up of enrollment clips, using the measured noise profile. |
| **librosa 1.0.0** | wheels resolve (numba, llvmlite: about 100 MB, on D:) | MFCC + Δ + ΔΔ for the wake-word DTW layer (7.3); fallback pitch (`pyin`) |
| **fastdtw 0.3.4** | sdist, but installs and imports (pure-Python path; verified) | Wake-word DTW alignment (7.3) |
| **WeSpeaker ResNet34-LM** | **not on PyPI**; the official ONNX model is on Hugging Face (`Wespeaker/wespeaker-voxceleb-resnet34-LM`, CC-BY-4.0) and runs on the **already-installed onnxruntime** | A second, independent speaker embedding. It is fused with ECAPA; two different networks agree far less often on a wrong person than either one alone. Kaldi fbank comes from the installed torchaudio. |
| **demucs 4.1.0** | resolves (lameenc, sphn) | **Song path only**: separates his singing from background music before lyric transcription. **Never on the lock path**, which needs tens of ms; demucs takes seconds per clip on this CPU-only torch. |
| **praat-parselmouth, noisereduce, yt-dlp, shazamio, pycaw** | as in 4.0 | as in 4.0 |
| **cryptography** + Windows DPAPI (`win32crypt`) | both **already installed** | 7.4 |
| sounddevice, scipy.signal, torchaudio, speechbrain | already installed | as before |

### 7.2 Packages and code: not adopted, and why

- **pyaudio:** a second binding to the same PortAudio library that sounddevice already wraps. Two copies of one driver add nothing.
- **NVIDIA NeMo / Riva:** Linux-first. Riva needs a Docker inference server on a data-centre-class GPU. Neither is supported on Windows 11 with an RTX 3050 6 GB, and the install runs to multiple GB.
- **MATLAB plus its Audio, System Identification and Statistics toolboxes:** MATLAB is not installed and is licensed per toolbox. scikit-learn does the same GMM, UBM and SVM mathematics in-process.
- **The MATLAB script's maths**, which is replaced and not ported:
  - `posterior()` returns a *negative* log-likelihood, not a log-likelihood.
  - A sigmoid of raw likelihood **without a UBM ratio** is not a probability of anything.
  - Fixed 70/30 weights are guesses.
  - The DTW runs on free text, so it compares different words.

  In this design the weights are **learned** by the SVM from his clips vs real impostors, and the 0.998 bar becomes a **measured** 99.8% impostor-rejection rate (section 3.1).
- **"Only a valid vocal match can generate the identical key"** (biometric key generation): voice embeddings differ on every utterance and more when he is ill, so a key derived from them would lock him out. Templates are encrypted at rest instead (7.4).
- **HDEMUCS for the noise profile:** the noise profile is a plain spectral measurement of silence, so no neural separator is needed for it.

### 7.3 Behavioural layer upgraded: wake-word DTW (text-dependent)

- Cadence on free-form commands is weak, because the words differ every time. But **every** voice command contains the same word: "Jarvis".
- That word is cut out of the audio using Whisper word timestamps, which the wake pass already produces.
- It is turned into MFCC + Δ + ΔΔ frames (librosa, cepstral mean-normalised) and aligned with **fastdtw** against his enrolled "Jarvis" templates.
- s_dtw is the minimum normalised path cost over the templates.
- This is the "how you stretch vowels and accent words against your saved profile" from the MATLAB brief, applied where it is valid: identical text.
- Enrollment gains **5 short "Jarvis" utterances** (normal, quick, drawn-out, quiet, from across the room), plus the "Jarvis" inside the command phrases.
- The free-text cadence stats (4.4, layer 3) stay as a minor feature.

**Fusion vector** (input to the SVM, which is Platt-calibrated): [s_ecapa, s_wespeaker, s_gmm_llr, s_vtl, s_dtw, s_cadence].

**Fast path:** ECAPA and WeSpeaker run in parallel threads. Both at or above their fast thresholds means accept. Either below the floor means reject. Anything else is the grey zone, which computes all layers and lets the SVM decide.

### 7.4 Template security (the brief's cryptography and hashlib items)

- **Encryption at rest** covers the voiceprint centroids, the GMM, the SVM, the DTW templates, and the enrollment WAVs on D:.
  - They are encrypted with **AES-256-GCM** (`cryptography`).
  - The 32-byte key is generated once and stored **protected by Windows DPAPI** for his Windows account (`win32crypt.CryptProtectData`). Copying the D: folder to another PC or another account yields unreadable files.
- **Tamper check:** `voiceprint.json` and `voice_calibration.json` carry an **HMAC-SHA256** under a DPAPI-protected key. If someone edits a threshold to 0.0, the HMAC fails, the **lock stays closed**, and a loud log line names the file. Face and typed commands still work, and re-enrolling repairs it.
- **Honest limit:** DPAPI protects against another user or another machine. It does not protect against malware already running as Gautam.

### 7.5 Capture path (the 48 kHz stream snippet)

The snippet passes `device_id=`, which `sd.InputStream` does not accept; the parameter is `device=`. Opening a 48 kHz shared-mode stream does **not** bypass Windows audio enhancements. Only WASAPI **exclusive** mode does, via `sd.WasapiSettings(exclusive=True)`, and exclusive mode **locks the microphone away from every other app** (WhatsApp and Discord calls), which matters for an always-listening assistant.

So:
- **The default capture stays as it is today** (16 kHz shared mode, proven working, per RULE 1).
- A new calibration step, **"mic path"**:
  - reads the device's native rate and channel count;
  - records 3 s in shared mode at the native rate and 3 s in exclusive mode (if the driver allows it);
  - measures the noise floor, peak and an AGC indicator (level variance across a steady tone of his voice) for each;
  - reports the difference.
- **Opt-in switches:**
  - `JARVIS_MIC_NATIVE=1` captures at the native rate (48 kHz float32 mono). RNNoise runs at 48 kHz, then `resample_poly` brings it to 16 kHz for the models.
  - `JARVIS_MIC_EXCLUSIVE=1` adds exclusive mode.

  Both are written to `voice_calibration.json` only if he confirms them at the end of calibration.

### 7.6 Calibration protocol

His three phases map one-to-one onto the steps:

| His phase | Calibration step(s) |
|---|---|
| 1. Isolation calibration ("zero speaking") | Step 1, noise floor (now 8 s), plus the new step 1b, mic path (7.5) |
| 2. Dynamic accent mapping ("Sphinx of black quartz…") | Step 4: the passage + command phrases + the 5 "Jarvis" DTW templates |
| 3. Fever and congestion simulation ("pin your nostrils / sound raspy") | Step 4 optional acted states (fatigued, congested, strained). These are **real** recordings, combined with the simulated variants (4.3). |

Final order: 1 noise floor → 1b mic path → 2 mic level → 3 claps → 4 voice (healthy passage, commands, Jarvis ×5, song, acted states) → 5 singing fit → 6 build and measured report (FAR on 20 held-out LibriSpeech speakers, sick-voice acceptance per state, latency per layer, thresholds) → 7 save, signed and encrypted.

### 7.7 Build-order change

Step 0 adds RNNoise, librosa, fastdtw, demucs, and the WeSpeaker ONNX download. Step 3 (lock v2) adds the WeSpeaker layer, the DTW layer and template security. Steps 4 to 8 are unchanged.

## 8. Measured while planning (2026-10-04, after the D: install). These override sections 4 and 7 where they differ.

- **Install:** all packages are in `D:\jarvis-stack\pylib` (232 MB). They were installed with `--no-deps` from one resolved list, and all import.
  - noisereduce takes **8.9 s to import**, so it is imported lazily, only during enrollment and calibration.
- **Downloads:** WeSpeaker ResNet34-LM ONNX (26.5 MB) and its `config.yaml` are in `D:\jarvis-stack\voice\models\wespeaker\`. The config is fbank80 with 25/10 ms frames and 256-dim embeddings.
- **RNNoise (pyrnnoise 0.4.5) costs about 77 ms per second of audio** on this CPU (153 ms per 2 s, steady state), so a 5 s utterance would cost about 385 ms.
  - It expects int16-scale input and returns int16.
  - It is therefore **not on the lock's fast path**. It is used for enrollment clip clean-up, calibration, and the song clip before lyric transcription.
  - The lock path keeps only the cheap deterministic stages: high-pass, hum notches and de-click.
  - Speech enhancement in front of a speaker-verification model often *hurts* verification (its artefacts are not in the model's training data), so this is also the more accurate choice.
- **Praat via parselmouth:** formants and pitch for 3 s of audio take **24 ms**. On a synthetic vowel with resonances at 700/1200 Hz it measured F1 = 732 Hz and F2 = 1207 Hz, with F0 = 120.3 Hz for a true 120 Hz.
  - With only 4 synthetic resonances and `max_number_of_formants=5`, Praat inserts a spurious one. Test vowels therefore use 5 resonances (adding 4500 Hz), as real male speech has.
- **pycaw:** `AudioUtilities.GetSpeakers()._dev.Activate(IAudioMeterInformation)` then `GetPeakValue()` takes **0.03 ms**. It returns 0.0 when the PC is silent.
- **The DTW layer needs impostors who say "Jarvis".** LibriSpeech speakers never do, and comparing their other words to his "Jarvis" would make DTW look perfect and teach the fusion to over-trust it.
  - So the DTW threshold is fitted against **Kokoro voices** (`D:\jarvis-stack\kokoro`, already installed) saying the wake phrases. These are synthetic, labelled as such in the report.
  - DTW is **not** an SVM input. In the grey zone it is an extra check: accept iff p ≥ P_accept **and** (the DTW cost is within threshold, **or** no "Jarvis" was located).
  - His "Jarvis" templates include their simulated-sick variants, so a cold does not break the check.
- **Free-text cadence (words per second, pauses) is dropped.** Impostor text differs from his, so it measures the sentence, not the speaker (YAGNI).
- **Final fusion vector:** [s_ecapa, s_wespeaker, s_gmm_llr, s_vtl]. Kokoro voices are also added as extra impostor negatives, alongside LibriSpeech.
- **Baseline suite before any change:** 2562 passed, 2 failed, 28 deselected (141 s).
  - The 2 failures (`test_phone_bridge.py::test_no_adb_at_all_is_ABSENT` and `test_phone_engine.py::test_phone_tools_are_not_registered_without_adb`) depend on whether adb exists on this machine. They predate this work, which leaves them alone.
