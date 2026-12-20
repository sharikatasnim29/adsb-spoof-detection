import numpy as np
from adsb.synth import make_iq
from adsb.demod import demodulate

IDENT = "8D4840D6202CC371C32CE0576098"
EVEN  = "8D40621D58C382D690C8AC2863A7"

def test_clean_roundtrip():
    mag = np.abs(make_iq(IDENT, snr_db=60, pad=100, seed=1))
    assert demodulate(mag) == [(100, IDENT)]

def test_moderate_noise_roundtrip():
    for seed in range(50):
        mag = np.abs(make_iq(IDENT, snr_db=15, pad=100, seed=seed))
        assert (100, IDENT) in demodulate(mag)

def test_two_messages_in_one_stream():
    stream = np.concatenate([
        make_iq(IDENT, snr_db=30, pad=100, seed=1),
        make_iq(EVEN, snr_db=30, pad=100, seed=2),
    ])
    found = demodulate(np.abs(stream))
    assert [m for _, m in found] == [IDENT, EVEN]

def test_noise_never_produces_wrong_message():
    # At 0 dB many messages get lost, but any message that IS accepted must be correct.
    for seed in range(100):
        mag = np.abs(make_iq(IDENT, snr_db=0, pad=100, seed=seed))
        for _, msg in demodulate(mag):
            assert msg == IDENT