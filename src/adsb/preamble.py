import numpy as np

HIGH = [0, 2, 7, 9]                           
LOW  = [1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15]  

TEMPLATE = np.zeros(16)
TEMPLATE[HIGH] = 1 / len(HIGH)
TEMPLATE[LOW] = -1 / len(LOW)

def preamble_score(mag: np.ndarray) -> np.ndarray:

    return np.correlate(mag, TEMPLATE, mode="valid")

def find_preambles(mag: np.ndarray, threshold: float = 0.5, guard: int = 8) -> np.ndarray:
 
    score = preamble_score(mag)
    candidates = []
    for n in np.flatnonzero(score > threshold):
        lo, hi = max(0, n - guard), min(len(score), n + guard + 1)
        if score[n] >= score[lo:hi].max(): 
            candidates.append(n)
    return np.array(candidates, dtype=int)
