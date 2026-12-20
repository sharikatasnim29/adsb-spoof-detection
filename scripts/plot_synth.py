import sys; sys.path.insert(0, "src")
import numpy as np
import matplotlib.pyplot as plt
from adsb.synth import make_iq

IDENT = "8D4840D6202CC371C32CE0576098"
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for ax, snr in zip(axes, [30, 10, 3]):
    ax.plot(np.abs(make_iq(IDENT, snr_db=snr, seed=1)))
    ax.set_title(f"SNR = {snr} dB")
axes[-1].set_xlabel("sample (0.5 µs each)")
plt.tight_layout(); plt.savefig("synth_snr.png", dpi=150); plt.show()