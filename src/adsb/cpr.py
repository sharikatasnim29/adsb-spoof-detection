import math
from .decode import airborne_position_fields

NZ = 15  # number of latitude zones between equator and pole in CPR

def nl(lat: float) -> int:
    """Number of longitude zones at this latitude."""
    lat = abs(lat)
    if lat == 0:
        return 59
    if lat == 87:
        return 2
    if lat > 87:
        return 1
    a = 1 - math.cos(math.pi / (2 * NZ))
    b = math.cos(math.pi / 180 * lat) ** 2
    return math.floor(2 * math.pi / math.acos(1 - a / b))

def cpr_global(lat_e, lon_e, lat_o, lon_o, even_is_latest: bool):
    """Combine one even and one odd CPR pair (raw 17-bit integers) into (lat, lon)."""
    ye, xe = lat_e / 131072, lon_e / 131072     # scale 17-bit ints to 0..1
    yo, xo = lat_o / 131072, lon_o / 131072

    j = math.floor(59 * ye - 60 * yo + 0.5)     # which latitude zone we are in
    lat_even = (360 / 60) * (j % 60 + ye)
    lat_odd = (360 / 59) * (j % 59 + yo)
    if lat_even >= 270: lat_even -= 360
    if lat_odd >= 270: lat_odd -= 360

    if nl(lat_even) != nl(lat_odd):
        return None                              # crossed a zone boundary: need a fresh pair
    n = nl(lat_even)

    if even_is_latest:
        lat, ni, x = lat_even, max(n, 1), xe
    else:
        lat, ni, x = lat_odd, max(n - 1, 1), xo
    m = math.floor(xe * (n - 1) - xo * n + 0.5)  # which longitude zone we are in
    lon = (360 / ni) * (m % ni + x)
    if lon >= 180: lon -= 360
    return lat, lon

def position_from_pair(msg_a, t_a, msg_b, t_b):
    """Two airborne position messages (any order) with timestamps -> (lat, lon) or None."""
    odd_a, lat_a, lon_a, _ = airborne_position_fields(msg_a)
    odd_b, lat_b, lon_b, _ = airborne_position_fields(msg_b)
    if odd_a == odd_b:
        return None                              # need one even and one odd
    if odd_a:
        (lat_o, lon_o, t_o), (lat_e, lon_e, t_e) = (lat_a, lon_a, t_a), (lat_b, lon_b, t_b)
    else:
        (lat_e, lon_e, t_e), (lat_o, lon_o, t_o) = (lat_a, lon_a, t_a), (lat_b, lon_b, t_b)
    return cpr_global(lat_e, lon_e, lat_o, lon_o, even_is_latest=t_e > t_o)