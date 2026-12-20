import sys; sys.path.insert(0, "src")
import numpy as np
import matplotlib.pyplot as plt
from adsb.synth import make_iq
from adsb.demod import demodulate

IDENT = "8D4840D6202CC371C32CE0576098"
TRIALS = 300
snrs = list(range(0, 17, 2))
success, wrong = [], 0

for snr in snrs:
    ok = 0
    for seed in range(TRIALS):
        mag = np.abs(make_iq(IDENT, snr_db=snr, pad=100, seed=seed))
        msgs = [m for _, m in demodulate(mag)]
        ok += int(IDENT in msgs)
        wrong += sum(m != IDENT for m in msgs)
    success.append(ok / TRIALS)
    print(f"SNR {snr:2d} dB: decoded {ok / TRIALS:.1%}")

print("Wrong messages accepted in total:", wrong)

plt.figure(figsize=(6, 4))
plt.plot(snrs, success, "o-")
plt.xlabel("SNR (dB)"); plt.ylabel("Fraction of messages decoded")
plt.title("Full receiver: decoding success vs SNR")
plt.grid(alpha=0.3); plt.ylim(0, 1.05)
plt.tight_layout(); plt.savefig("decoder_vs_snr.png", dpi=150); plt.show()