import numpy as np

HIGH = [0, 2, 7, 9]                           # where pulses should be
LOW  = [1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15]  # where it should be quiet

# Template: +1/4 on each pulse position, -1/12 on each quiet position.
# The weights sum to zero, so a flat signal (just noise) scores ~0.
TEMPLATE = np.zeros(16)
TEMPLATE[HIGH] = 1 / len(HIGH)
TEMPLATE[LOW] = -1 / len(LOW)

def preamble_score(mag: np.ndarray) -> np.ndarray:
    """Score every start position: score[n] says how preamble-like mag[n:n+16] is."""
    return np.correlate(mag, TEMPLATE, mode="valid")

def find_preambles(mag: np.ndarray, threshold: float = 0.5, guard: int = 8) -> np.ndarray:
    """Return start indices of candidate messages (local score peaks above threshold)."""
    score = preamble_score(mag)
    candidates = []
    for n in np.flatnonzero(score > threshold):
        lo, hi = max(0, n - guard), min(len(score), n + guard + 1)
        if score[n] >= score[lo:hi].max():    # keep only the best spot in the neighborhood
            candidates.append(n)
    return np.array(candidates, dtype=int)