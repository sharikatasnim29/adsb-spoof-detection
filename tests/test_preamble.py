import numpy as np
from adsb.synth import make_iq
from adsb.preamble import preamble_score, find_preambles

IDENT = "8D4840D6202CC371C32CE0576098"

def test_clean_signal_best_score_at_true_start():
    mag = np.abs(make_iq(IDENT, snr_db=60, pad=100, seed=1))
    score = preamble_score(mag)
    assert np.argmax(score) == 100
    assert score[100] > 0.95

def test_noise_only_has_no_strong_score():
    rng = np.random.default_rng(0)
    noise_power = 0.1                     # same as 10 dB SNR relative to pulses of strength 1
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(5000) + 1j * rng.standard_normal(5000)
    )
    assert preamble_score(np.abs(noise)).max() < 0.5

def test_true_start_found_at_moderate_snr():
    for seed in range(50):
        mag = np.abs(make_iq(IDENT, snr_db=15, pad=100, seed=seed))
        assert 100 in find_preambles(mag, threshold=0.4)