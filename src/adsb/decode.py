CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######"

def _me(msg_hex: str) -> int:
 
    return (int(msg_hex, 16) >> 24) & ((1 << 56) - 1)

def parse_header(msg_hex: str):
    value = int(msg_hex, 16)
    df = value >> 107                    
    icao = (value >> 80) & 0xFFFFFF     
    tc = _me(msg_hex) >> 51           
    return df, f"{icao:06X}", tc

def decode_callsign(msg_hex: str) -> str:
    me = _me(msg_hex)
    chars = [CHARSET[(me >> (42 - 6 * i)) & 0x3F] for i in range(8)]
    return "".join(chars).replace("_", "").replace("#", "").strip()

def airborne_position_fields(msg_hex: str):
  
    me = _me(msg_hex)
    alt12 = (me >> 36) & 0xFFF          
    odd = (me >> 34) & 1                
    lat_cpr = (me >> 17) & 0x1FFFF   
    lon_cpr = me & 0x1FFFF      
    return odd, lat_cpr, lon_cpr, alt12

def decode_altitude(alt12: int):
    """Altitude in feet, or None if the Q bit is 0 (old Gillham coding, not handled)."""
    if not (alt12 >> 4) & 1:              # Q bit
        return None
    n = ((alt12 & 0xFE0) >> 1) | (alt12 & 0xF)   # drop the Q bit, close the gap
    return n * 25 - 1000
