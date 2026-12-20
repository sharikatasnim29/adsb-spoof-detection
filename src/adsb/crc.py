GENERATOR = 0x1FFF409  # Mode S CRC-24 polynomial (25 bits)

def crc_remainder(msg_hex: str) -> int:
    """Return the CRC-24 remainder of a full message. 0 means valid."""
    value = int(msg_hex, 16)
    nbits = len(msg_hex) * 4
    for i in range(nbits - 24):
        if value & (1 << (nbits - 1 - i)):
            value ^= GENERATOR << (nbits - 25 - i)
    return value & 0xFFFFFF