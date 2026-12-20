CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######"

def _me(msg_hex: str) -> int:
    """56-bit ME field: bits 32-87 of the 112-bit message."""
    return (int(msg_hex, 16) >> 24) & ((1 << 56) - 1)

def parse_header(msg_hex: str):
    value = int(msg_hex, 16)
    df = value >> 107                    # bits 0-4
    icao = (value >> 80) & 0xFFFFFF      # bits 8-31
    tc = _me(msg_hex) >> 51              # first 5 bits of ME
    return df, f"{icao:06X}", tc

def decode_callsign(msg_hex: str) -> str:
    me = _me(msg_hex)
    chars = [CHARSET[(me >> (42 - 6 * i)) & 0x3F] for i in range(8)]
    return "".join(chars).replace("_", "").replace("#", "").strip()

def airborne_position_fields(msg_hex: str):
    """Return (odd_flag, lat_cpr, lon_cpr, alt_code) from an airborne position message."""
    me = _me(msg_hex)
    alt12 = (me >> 36) & 0xFFF           # ME bits 8-19
    odd = (me >> 34) & 1                  # ME bit 21: 0 = even frame, 1 = odd frame
    lat_cpr = (me >> 17) & 0x1FFFF        # 17 bits
    lon_cpr = me & 0x1FFFF                # 17 bits
    return odd, lat_cpr, lon_cpr, alt12

def decode_altitude(alt12: int):
    """Altitude in feet, or None if the Q bit is 0 (old Gillham coding, not handled)."""
    if not (alt12 >> 4) & 1:              # Q bit
        return None
    n = ((alt12 & 0xFE0) >> 1) | (alt12 & 0xF)   # drop the Q bit, close the gap
    return n * 25 - 1000