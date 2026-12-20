import sys; sys.path.insert(0, "src")
import numpy as np
import matplotlib.pyplot as plt
from adsb.synth import make_iq
from adsb.preamble import find_preambles

IDENT = "8D4840D6202CC371C32CE0576098"
TRIALS = 200
snrs = list(range(0, 21, 2))
detected, extra = [], []

for snr in snrs:
    hits, extras = 0, 0
    for seed in range(TRIALS):
        mag = np.abs(make_iq(IDENT, snr_db=snr, pad=100, seed=seed))
        found = find_preambles(mag, threshold=0.5)
        hits += int(100 in found)
        extras += len([c for c in found if c != 100])
    detected.append(hits / TRIALS)
    extra.append(extras / TRIALS)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(snrs, detected, "o-"); ax[0].set_ylim(0, 1.05)
ax[0].set_xlabel("SNR (dB)"); ax[0].set_ylabel("P(true preamble found)")
ax[0].set_title("Detection probability")
ax[1].plot(snrs, extra, "o-r")
ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("false candidates per message")
ax[1].set_title("False candidates")
plt.tight_layout(); plt.savefig("detection_vs_snr.png", dpi=150); plt.show()