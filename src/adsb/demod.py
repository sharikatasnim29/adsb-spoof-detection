import numpy as np
from .crc import crc_remainder
from .preamble import find_preambles

PREAMBLE_LEN = 16   

def slice_bits(mag: np.ndarray, start: int, nbits: int = 112):

    data = mag[start + PREAMBLE_LEN : start + PREAMBLE_LEN + 2 * nbits]
    if len(data) < 2 * nbits:
        return None                
    first, second = data[0::2], data[1::2]
    return (first > second).astype(int)

def bits_to_hex(bits) -> str:
    value = int("".join(map(str, bits)), 2)
    return f"{value:0{len(bits) // 4}X}"

def demodulate(mag: np.ndarray, threshold: float = 0.5):
    messages = []
    for start in find_preambles(mag, threshold):
        bits = slice_bits(mag, int(start))
        if bits is None:
            continue
        msg = bits_to_hex(bits)
        if crc_remainder(msg) == 0:    
            messages.append((int(start), msg))
    return messages
