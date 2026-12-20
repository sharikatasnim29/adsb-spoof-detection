# ADS-B Receiver and Spoofing Detection

A software ADS-B receiver built from scratch (radio samples to altitude and position), followed by an experiment on how well simple detectors can spot spoofed aircraft in real air-traffic data.

ADS-B is the broadcast that aircraft use to announce their identity, position and altitude on 1090 MHz. It has no authentication, so anyone with a transmitter can inject fake aircraft. This project asks two questions:

1. Can I build the receiver chain myself and show that it works, including how it degrades in noise?
2. If a fake aircraft appears in real traffic, which kinds of fake can simple detectors catch, and which get through?

> **Scope, stated up front.** I had no radio hardware, so the radio side is **simulated** (synthetic samples with added noise). The detection experiments use **real tracks from the OpenSky Network**, which are already decoded, so they do not pass through my decoder. All attacks are **injected by me** into those tracks, because labeled real attacks are scarce. Details and consequences are in [Limitations](#limitations).

## Pipeline

```
Part 1: receiver (simulated radio)             Part 2: spoofing detection (real traffic)

IQ samples (2 MS/s, with noise)                OpenSky state vectors (real aircraft)
   -> magnitude                                   -> clean, split into tracks
   -> preamble detection (matched filter)         -> motion features (implied speed, course,
   -> PPM bit slicing                                acceleration, turn rate, rolling wobble)
   -> CRC-24 check (accept / reject)              -> inject attacks (jump / velocity / ghost)
   -> fields: ICAO, callsign, altitude,           -> physics rules + Isolation Forest
      CPR position (even/odd pair)                -> recall per attack, false alarm rate
```

## Part 1: The receiver

Everything below is written from scratch in `src/adsb/`. The library pyModeS is used only to cross-check my output.

| Stage | Module | What it does |
|---|---|---|
| Signal generator | `synth.py` | Encodes a message as PPM pulses with a random carrier phase and noise at a chosen SNR |
| Preamble detection | `preamble.py` | Matched filter on the 16-sample preamble pattern, with peak picking |
| Demodulation | `demod.py` | Hard decision per bit (compare the two half-bit samples); CRC-24 decides what is accepted |
| Error check | `crc.py` | Mode S CRC-24 (generator 0x1FFF409) |
| Field decoding | `decode.py`, `cpr.py` | DF, ICAO address, callsign, altitude (Q-bit), CPR global position from an even/odd pair |

**Validation.** Known test messages decode to the expected callsign, altitude and position; every field I decode agrees with pyModeS; and an end-to-end test goes from synthetic samples to latitude and longitude.

**Performance in noise.** Each SNR level uses 300 simulated messages. "Decoded" means the correct message was recovered and passed the CRC.

| SNR (dB) | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Decoded | 0% | 0% | 0% | 0% | 8% | 66.3% | 98.7% | 100% | 100% |

![Decoding success vs SNR](figures/decoder_vs_snr.png)

Decoding becomes reliable around 12 dB. Below about 8 dB the preamble detector and the bit decisions fail. Across all 2,700 simulated messages, the receiver **never accepted a wrong message**: the CRC turns noise into lost messages instead of false ones.

![Synthetic signal at three SNR levels](figures/synth_snr.png)

## Part 2: Spoofing detection

**Data.** Anonymous OpenSky Network API, one 5 x 5 degree box over the Netherlands and Belgium (latitude 50-55, longitude 2-7), 130 successful polls at about 10 s spacing. After cleaning (airborne only, minimum 30 m/s, duplicates removed, tracks of at least 10 points) there are about 16,000 rows in 428 tracks. Time steps are irregular (median 15 s) because some requests timed out, so all features use the real time difference.

**Split.** 70% of aircraft are used for training (clean only), 30% for testing. Splitting by aircraft keeps any flight from appearing in both sets.

**Features** (per row): implied speed vs reported speed, direction of motion vs reported heading, acceleration and turn rate, plus the rolling standard deviation (8 samples) of each. These are log-scaled before the Isolation Forest.

**Attacks injected into the test set** (all simulated):

| Attack | What is done | Events |
|---|---|---|
| Position jump | One position displaced by 5-50 km | 25 |
| Velocity mismatch | Reported speed scaled by 1.3-2x (or its inverse) and heading offset by 30-120 degrees, for 6-15 consecutive messages, positions left real | 20 |
| Ghost aircraft | Fake aircraft on a perfect straight line at constant speed (40 points each) | 20 |

**Detectors.**
- *Physics rules:* flag a row if any of four quantities (speed error, course error, acceleration, turn rate) exceeds the 99.9th percentile of clean training data.
- *Isolation Forest:* trained on clean data only; flags the 1% most unusual training rows' score level.
- *Combined:* flag if either fires.

### Results

Recall = share of attack rows flagged. False alarm rate = share of clean rows flagged.

| Detector | Jump (50 rows) | Velocity (184 rows) | Ghost (740 rows) | False alarms |
|---|---|---|---|---|
| Physics rules | 98.0% | 66.3% | 0% | 0.6% |
| Isolation Forest | 92.0% | 69.0% | 100% | 2.3% |
| **Combined** | **98.0%** | **88.0%** | **100%** | 2.4% |

![Recall by attack type](figures/results_recall.png)

**What this shows**

1. **The two detectors are complementary.** Physics rules catch attacks that break the laws of motion. They cannot see a fake that obeys them. The Isolation Forest catches the ghost because it is too regular to be real. Combined, velocity-attack recall (88%) is higher than either alone.
2. **A debugging story worth keeping.** My first Isolation Forest caught 0% of ghosts. A diagnostic showed the ghosts were clearly different (their rolling noise was exactly zero, while 95% of real rows were above 2 m/s), but the features had heavy tails, so random splits almost never isolated the "too quiet" corner. Putting the features on a log scale raised ghost recall from 0% to 100%.
3. **The ghost result is fragile.** My ghosts had zero noise, which is unrealistic. I repeated the test with increasing noise (level 1 = about 10 m position jitter, 0.5 m/s speed jitter, 0.2 degrees heading jitter, plus up to 3 s timing jitter):

| Ghost noise | 0 | 0.1 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| Isolation Forest ghost recall | 100% | 93% | 6% | 1% | 0% | 0% |
| Physics rules ghost recall | 0% | 0% | 0% | 0% | 0% | 0% |

![Ghost recall vs attacker noise](figures/ghost_noise_sweep.png)

Detection collapses once the attacker adds even a small amount of noise (roughly 1-2 m of position jitter). The detector recognizes "an aircraft with no sensor noise", not "a fake aircraft". The noise scale is my own estimate and is not calibrated to real sensors, so the meaningful result is the shape of the curve, not the exact noise level.

**Security takeaway.** Checking whether messages look plausible is not enough against an attacker who imitates normal statistics. An independent check is needed, such as verifying a claimed position against where several ground receivers actually measure the signal arriving from.

## Limitations

- **Simulated radio.** The synthetic signal has additive noise only: no multipath, no overlapping messages, no frequency offset, no receiver gain variation. The preamble detector uses a fixed threshold that assumes a known pulse level, whereas real receivers estimate it adaptively. No real over-the-air capture is included.
- **The decoder and the detection experiments are separate.** Detection uses OpenSky's decoded data. My decoder covers identification, altitude and position, but not velocity messages.
- **Small, narrow dataset.** One region, one short time window, 130 polls. Traffic at other times or places may look different.
- **Few attack events.** 25 jump events (50 rows) and 20 velocity events. Recall for these is noisy, and I report no confidence intervals.
- **Unrealistic attack prevalence.** Attack rows are about 18% of the test set, far above reality. Precision therefore looks better than it would in practice (it is in `results/results.csv`), and the false alarm rate is the more meaningful number.
- **Evaluation edge effect.** Rolling features keep reflecting an attack for up to 7 rows afterwards. Those rows are labeled clean but get flagged, which overstates the false alarm rate, especially for the Isolation Forest.
- **"Clean" data is not guaranteed clean.** Real recordings contain glitches, so the normal class includes some real anomalies.
- **My own attacks.** They are simulations of my design. Replay attacks are not covered, and the ghost noise levels are not calibrated to real sensor behavior.
- **No tuning or cross-validation.** Thresholds were set once from training percentiles.

## Future work

Capture real signals with an RTL-SDR and compare against the simulation; calibrate attacker noise from real data; add replay attacks and event-level metrics (was each attack event caught?) instead of per-row metrics; add multi-receiver position verification as an independent check.

## Reproduce

Requires Python 3.11 or newer. Run all commands from the repository root.

```bash
git clone https://github.com/sharikatasnim29/adsb-spoof-detection.git
cd adsb-spoof-detection
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                          # unit tests

# Part 1: receiver figures
python scripts/plot_synth.py
python scripts/plot_detection.py
python scripts/plot_decoder.py

# Part 2: detection (the raw data is not included, see below)
python scripts/collect_opensky.py     # about 45 min, needs internet, uses anonymous API credits
python scripts/make_dataset.py        # builds train / attacked-test sets
python scripts/run_detection.py       # main results table and figure
python scripts/run_noise_sweep.py     # ghost noise experiment
```

`scripts/explore_tracks.py` prints summary statistics of the cleaned data, and `scripts/diagnose.py` reproduces the ghost-detection diagnosis from the debugging story above.

The OpenSky data is not committed. Collect your own with `collect_opensky.py` and check the OpenSky Network's current terms of use and API limits first. Results will differ slightly with a different recording.

## Repository layout

```
src/adsb/     receiver and analysis code (synth, preamble, demod, crc, decode, cpr, tracks, attacks, detect)
tests/        unit tests, including cross-checks against pyModeS
scripts/      experiments that produce the figures and results
figures/      plots used in this README
results/      result tables (CSV)
```

## Tools and credits

Python, NumPy, pandas, scikit-learn, matplotlib, pytest. pyModeS is used only to verify decoded fields. Flight data from the [OpenSky Network](https://opensky-network.org). The example Mode S messages used as test vectors come from *The 1090 Megahertz Riddle* by Junzi Sun.
