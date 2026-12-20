import numpy as np
import pytest
from pyModeS import decode

from adsb.decode import parse_header, decode_callsign, airborne_position_fields, decode_altitude
from adsb.cpr import nl, position_from_pair
from adsb.synth import make_iq
from adsb.demod import demodulate

IDENT = "8D4840D6202CC371C32CE0576098"
EVEN  = "8D40621D58C382D690C8AC2863A7"
ODD   = "8D40621D58C386435CC412692AD6"

def test_fields():
    assert airborne_position_fields(EVEN)[:3] == (0, 93000, 51372)
    assert airborne_position_fields(ODD)[:3] == (1, 74158, 50194)

def test_altitude():
    assert decode_altitude(airborne_position_fields(EVEN)[3]) == 38000
    assert decode_altitude(airborne_position_fields(ODD)[3]) == 38000

def test_nl():
    assert nl(0) == 59
    assert nl(52.2572) == 36
    assert nl(87) == 2
    assert nl(88) == 1

def test_position_even_latest():
    lat, lon = position_from_pair(ODD, 0.0, EVEN, 1.0)
    assert lat == pytest.approx(52.2572, abs=1e-3)
    assert lon == pytest.approx(3.91937, abs=1e-3)

def test_position_odd_latest():
    lat, lon = position_from_pair(EVEN, 0.0, ODD, 1.0)
    assert lat == pytest.approx(52.26578, abs=1e-3)
    assert lon == pytest.approx(3.9388, abs=1e-3)

def test_same_parity_gives_none():
    assert position_from_pair(EVEN, 0.0, EVEN, 1.0) is None

# --- cross-checks against the pyModeS library ---

def test_ident_matches_pymodes():
    ref = decode(IDENT)
    _, icao, tc = parse_header(IDENT)
    assert icao == ref["icao"]
    assert tc == ref["typecode"]
    assert decode_callsign(IDENT) == ref["callsign"].replace("_", "").strip()
    assert ref["crc_valid"]

def test_position_matches_pymodes():
    results = decode([EVEN, ODD], timestamps=[1.0, 2.0])
    ref = results[1]                              # the pair resolves at the second message
    lat, lon = position_from_pair(EVEN, 1.0, ODD, 2.0)
    assert lat == pytest.approx(ref["latitude"], abs=1e-3)
    assert lon == pytest.approx(ref["longitude"], abs=1e-3)

# --- the whole chain: samples -> messages -> position ---

def test_end_to_end_from_samples():
    stream = np.concatenate([
        make_iq(EVEN, snr_db=30, pad=100, seed=1),
        make_iq(ODD, snr_db=30, pad=100, seed=2),
    ])
    found = demodulate(np.abs(stream))
    assert [m for _, m in found] == [EVEN, ODD]
    (s0, m0), (s1, m1) = found
    lat, lon = position_from_pair(m0, s0 / 2e6, m1, s1 / 2e6)   # 2e6 samples per second
    assert lat == pytest.approx(52.26578, abs=1e-3)
    assert lon == pytest.approx(3.9388, abs=1e-3)