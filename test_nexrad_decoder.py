#!/usr/bin/env python3
"""Offline self-test for the pure-Python NEXRAD decoder."""
import struct
import nexrad_scanner as n


def check_scan_metadata():
    ptr = 44
    block = bytearray(ptr + 52)
    struct.pack_into('>4sH', block, ptr, b'RVOL', 52)
    struct.pack_into('>H', block, ptr + 40, 35)
    assert n._msg31_vcp(block, [ptr]) == 35
    assert n._msg31_vcp(block[:-1], [ptr]) is None
    struct.pack_into('>H', block, ptr + 40, 768)
    assert n._msg31_vcp(block, [ptr]) is None

    legacy = bytearray(n.AR2_BLOCKSIZE)
    struct.pack_into('>IH', legacy, 0, 12345, 100)
    struct.pack_into('>H', legacy, 44, 112)
    header = n._decode_message1(legacy, 0, len(legacy))['header']
    assert (header['date'], header['time_ms'], header['vcp']) == (100, 12345, 112)

    sweep = [
        {'header': {'date': 2, 'time_ms': 200, 'el_angle': -0.3}, 'moments': {'REF': {}}},
        {'header': {'date': 1, 'time_ms': 86399900, 'el_angle': 359.5}, 'moments': {'REFH': {}}},
        {'header': {'date': 1, 'time_ms': 100, 'el_angle': 3.0}, 'moments': {'VEL': {}}},
    ]
    assert n._sweep_scan(sweep, 'REF', 'REFH') == {
        'time_utc': '1970-01-01T23:59:59.900000+00:00', 'tilt_deg': -0.4,
    }
    assert n._sweep_scan(sweep, 'SW') == {'time_utc': None, 'tilt_deg': None}


check_scan_metadata()


def make(az, ref_values, vel_values, volume_location=None):
    hdr = struct.pack('>4sIHHfBxHBBBBfBBH', b'KIND', 12345, 100, 1, az, 0, 0, 1, 0, 1, 0, 0.5, 0, 0, 5)
    ref = struct.pack('>4sIHHHHhBBff', b'DREF', 0, len(ref_values), 1000, 250, 0, 0, 0, 8, 2.0, 66.0) + bytes(ref_values)
    vel = struct.pack('>4sIHHHHhBBff', b'DVEL', 0, len(vel_values), 1000, 250, 0, 0, 0, 8, 1.0, 129.0) + bytes(vel_values)
    vp = 112 + len(ref)
    if vp & 1:
        vp += 1
    volume = (struct.pack('>4sHBBffhH32x', b'RVOL', 52, 1, 0, *volume_location, 29)
              if volume_location is not None else b'')
    ptrs = [112, 52 if volume else 0, 0, vp, 0]
    body = hdr + struct.pack('>5I', *ptrs) + volume
    body += bytes(112 - len(body)) + ref
    body += bytes(vp - len(body)) + vel
    if (16 + len(body)) & 1:
        body += b'\0'
    mh = struct.pack('>HBBHHIHH', (16 + len(body)) // 2, 0, 31, 1, 100, 12345, 1, 1)
    return b'\0' * 12 + mh + body

site_metadata = {}
no_location = make(89, [120], [140])
assert len(n.decode_level2(no_location, site_metadata=site_metadata)) == 1
assert not site_metadata

bad_location = make(89, [120], [140], (float('nan'), -86.25, 241))
good_location = make(90, [120], [140], (39.75, -86.25, 241))
assert len(n.decode_level2(bad_location + good_location, site_metadata=site_metadata)) == 2
assert site_metadata == {'site': 'KIND', 'location': {'lat': 39.75, 'lon': -86.25, 'alt': 241}}

raw = make(90, [66, 80, 100, 120], [119, 120, 140, 160]) + make(91, [66, 80, 100, 120], [140, 140, 120, 110])
radials = n.decode_level2(raw, 30)
assert len(radials) == 2
returns, velocity, spectrum, dual, _, sweep, velocity_sweep = n._build_products(radials, 30)
assert returns and velocity
assert velocity_sweep == sweep
rotation = n._rotation_alert(velocity_sweep, 15)
assert rotation and 1 <= rotation['confidence'] <= 10


def make_cut(number, angle, moment_names):
    return [
        {
            "header": {**radial["header"], "el_num": number, "el_angle": angle},
            "moments": {name: radial["moments"][name] for name in moment_names},
        }
        for radial in radials
    ]


surveillance = make_cut(1, 0.527, ("REF",))
doppler = make_cut(2, 0.483, ("VEL",))
for radial in doppler:
    radial["moments"]["SW"] = {**radial["moments"]["VEL"], "values": [None, 2, 3, 4]}

split = n._build_products(surveillance + doppler, 1.5)
split_returns, split_velocity, split_spectrum, _, elevation, split_sweep, split_doppler = split
assert elevation == 1 and split_sweep == surveillance and split_doppler == doppler
assert split_returns == [gate for gate in returns if gate[1] <= 1.5]
assert split_velocity == [gate for gate in velocity if gate["range"] <= 1.5]
assert len(split_spectrum) == 4 and split_spectrum[0] == {"az": 90.0, "range": 1.25, "width_mps": 2}
assert n._rotation_alert(split_doppler, 15)

# Use different cuts, gate widths, and beam spacing to catch accidental
# reuse of reflectivity or velocity geometry for spectrum width.
velocity_only = make_cut(2, 0.483, ("VEL",))
spectrum_only = make_cut(3, 0.49, ("VEL",))
for radial in velocity_only:
    radial["header"]["az_spacing"] = 0.5
    radial["moments"]["VEL"] = {**radial["moments"]["VEL"], "gate_width_km": 0.125}
for radial, width in zip(spectrum_only, (0.5, 1.0)):
    radial["header"]["az_spacing"] = 1.0
    radial["moments"]["SW"] = {**radial["moments"].pop("VEL"), "gate_width_km": width}
geometry = {}
n._build_products(surveillance + velocity_only + spectrum_only, 30, doppler_gate_spacing=geometry)
assert geometry == {
    "velocity": {"spacing": (0.125, 0.5), "overrides": []},
    "spectrum_width": {"spacing": (0.5, 1.0), "overrides": [(91.0, 1.0, 1.0)]},
}
assert n._gate_spacing([{"header": {}, "moments": {"VEL": {"gate_width_km": 0.25}}}], "VEL") == {
    "spacing": (0.25, 1.0), "overrides": [],
}

# A later low sweep must not be substituted when the adjacent cut is at a
# different tilt or when the intervening cut is missing from the volume.
higher = make_cut(2, 0.9, ("VEL",))
later = make_cut(3, 0.5, ("VEL",))
assert n._build_products(surveillance + higher + later, 30)[1] == []
assert n._build_products(surveillance + later, 30)[1] == []

preferred = n._build_products(radials + doppler, 30)
assert preferred[1] == velocity and preferred[-1] == sweep
assert len(preferred[2]) == 6

print('NEXRAD decoder self-test: PASS')
print('  radials:', len(radials))
print('  reflectivity returns:', len(returns))
print('  velocity gates:', len(velocity))
print('  rotation confidence:', rotation['confidence'])
print('  split-cut selection, range, and unrelated-cut checks: PASS')
