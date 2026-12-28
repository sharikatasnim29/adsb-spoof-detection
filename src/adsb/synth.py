import numpy as np

PREAMBLE = [1,0,1,0,0,0,0,1,0,1,0,0,0,0,0,0]

def hex_to_bits(msg_hex: str) -> list[int]:
    n = len(msg_hex) * 4
    value = int(msg_hex, 16)
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]

def modulate(msg_hex: str) -> np.ndarray:

    samples = list(PREAMBLE)
    for bit in hex_to_bits(msg_hex):
        samples += [1, 0] if bit else [0, 1]
    return np.array(samples, dtype=float)

def make_iq(msg_hex: str, snr_db: float = 20, pad: int = 100, seed=None) -> np.ndarray:

    rng = np.random.default_rng(seed)
    signal = np.concatenate([np.zeros(pad), modulate(msg_hex), np.zeros(pad)])
    iq = signal * np.exp(1j * rng.uniform(0, 2 * np.pi))   # unknown carrier phase
    noise_power = 10 ** (-snr_db / 10)                      # pulse power is 1
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))
    )
    return iq + noise
