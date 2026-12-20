import pytest
from adsb.crc import crc_remainder
from adsb.decode import parse_header, decode_callsign

IDENT = "8D4840D6202CC371C32CE0576098"
EVEN  = "8D40621D58C382D690C8AC2863A7"
ODD   = "8D40621D58C386435CC412692AD6"

@pytest.mark.parametrize("msg", [IDENT, EVEN, ODD])
def test_valid_crc(msg):
    assert crc_remainder(msg) == 0

def test_bit_flip_detected():
    corrupted = f"{int(IDENT, 16) ^ (1 << 50):028X}"
    assert crc_remainder(corrupted) != 0

def test_header_ident():
    assert parse_header(IDENT) == (17, "4840D6", 4)

def test_header_position():
    assert parse_header(EVEN) == (17, "40621D", 11)
    assert parse_header(ODD) == (17, "40621D", 11)

def test_callsign():
    assert decode_callsign(IDENT) == "KLM1023"