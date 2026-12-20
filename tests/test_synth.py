import numpy as np
from adsb.synth import hex_to_bits, modulate, make_iq

IDENT = "8D4840D6202CC371C32CE0576098"

def test_bits_roundtrip():
    bits = hex_to_bits(IDENT)
    assert len(bits) == 112
    assert int("".join(map(str, bits)), 2) == int(IDENT, 16)

def test_modulate_length_and_preamble():
    s = modulate(IDENT)
    assert len(s) == 240
    assert list(s[:16]) == [1,0,1,0,0,0,0,1,0,1,0,0,0,0,0,0]

def test_first_bits_encoding():
    # DF17 = bits 1,0,0,0,1 -> [1,0] [0,1] [0,1] [0,1] [1,0]
    assert list(modulate(IDENT)[16:26]) == [1,0,0,1,0,1,0,1,1,0]

def test_iq_length_and_clean_signal():
    iq = make_iq(IDENT, snr_db=60, pad=100, seed=1)
    assert len(iq) == 440
    mag = np.abs(iq)
    assert mag[100] > 0.9        # first preamble pulse
    assert mag[101] < 0.1        # gap after it