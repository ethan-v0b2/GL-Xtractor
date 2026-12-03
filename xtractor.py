#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pig2obj.py - Gameloft .pig -> OBJ + FBX converter with texture extraction
===========================================================================

Pure-stdlib Python (no pip installs, Python 3.7+). Works on the Gameloft
"PIG" 3D model format used by Asphalt 8/9/Nitro, Despicable Me: Minion Rush,
Spider-Man Unlimited and other Gameloft games.

Usage:
    - Drag & drop one or more .pig files onto this file (Windows) or onto
      PIG_DragDrop.bat, or run:
          python pig2obj.py model.pig [more.pig ...] [folder/]

What it does, per .pig:
    * parses the node hierarchy, objects, LODs, meshes (positions, normals,
      UVs, indices), decompressing LZ4 geometry blocks when present
    * finds the textures the mesh materials reference (searched next to the
      pig, in a textures/ folder, or one/two folders up)
    * decodes PVR v2/v3, KTX (incl. LZ4-compressed 'JETLZ4' PVRs), PVRTC 2/4bpp,
      ETC1, DXT1/3/5 and common raw formats, and writes PNGs next to the mesh
    * writes  <name>.obj + <name>.mtl  and  <name>.fbx  (ASCII FBX, materials
      wired up, same style as PIG2FBX)

Options:
    --info            only print the file's structure, no conversion
    --no-obj / --no-fbx  skip that exporter
    --skip-textures   don't search/decode textures
    -q                quiet(er): only warnings and errors
"""

import math
import os
import re
import struct
import sys
import zlib

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# small binary helpers
# ---------------------------------------------------------------------------

def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def i16(b, o):
    return struct.unpack_from("<h", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def f32(b, o):
    return struct.unpack_from("<f", b, o)[0]


def read_str(b, o):
    """PIG strings: int16 length prefix + UTF-8 bytes. Returns (new_offset, text)."""
    n = u16(b, o)
    o += 2
    s = b[o:o + n].decode("utf-8", errors="replace")
    return o + n, s


# ---------------------------------------------------------------------------
# LZ4 (raw "block" flavour, as used by Gameloft geometry & JETLZ4 PVRs)
# ---------------------------------------------------------------------------

def lz4_decompress(src, dst_size=None):
    """Decompress an LZ4 *block* stream (no frame header) like the one
    PIG2FBX feeds its Lz4DecoderStream. Returns bytes.
    If dst_size is given the result is exactly that long, else it grows."""
    out = bytearray()
    if dst_size is not None:
        out = bytearray(dst_size)  # reserve capacity
    n = 0
    pos = 0
    end = len(src)

    def read_byte():
        nonlocal pos
        if pos >= end:
            return -1
        b = src[pos]
        pos += 1
        return b

    def read_writable(amount):
        """Return a bytearray we can append 'amount' bytes to; grows as needed."""
        return out

    while pos < end:
        tok = read_byte()
        if tok < 0:
            break

        lit_len = tok >> 4
        if lit_len == 15:
            while True:
                b = read_byte()
                if b < 0:
                    raise ValueError("LZ4: truncated extended literal length")
                lit_len += b
                if b != 255:
                    break

        # expand output if needed
        need = n + lit_len
        if need > len(out):
            out.extend(b"\x00" * (need - len(out)))
        out[n:need] = src[pos:pos + lit_len]
        pos += lit_len
        n = need

        if pos >= end:
            break  # last sequence is literals only

        if pos + 2 > end:
            raise ValueError("LZ4: truncated offset")
        offset = src[pos] | (src[pos + 1] << 8)
        pos += 2

        match_len = (tok & 0x0F) + 4
        if (tok & 0x0F) == 15:
            while True:
                b = read_byte()
                if b < 0:
                    raise ValueError("LZ4: truncated extended match length")
                match_len += b
                if b != 255:
                    break

        # copy match (handles overlap correctly)
        need = n + match_len
        if need > len(out):
            out.extend(b"\x00" * (need - len(out)))
        for i in range(match_len):
            out[n + i] = out[n + i - offset]
        n = need

    if dst_size is not None and n != dst_size:
        # be lenient: caller may have miscounted; truncate/pad
        if n < dst_size:
            out.extend(b"\x00" * (dst_size - n))
        else:
            del out[dst_size:]
    return bytes(out)


# ---------------------------------------------------------------------------
# PNG writer (stdlib, no PIL)
# ---------------------------------------------------------------------------

def write_png(path, w, h, rgba):
    """rgba: bytes, w*h*4, top row first. Writes an 8-bit RGBA PNG."""
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    stride = w * 4
    for y in range(h):
        raw.append(0)
        raw.extend(rgba[y * stride:(y + 1) * stride])
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# ---------------------------------------------------------------------------
# PVR v2 / v3 / KTX containers + the LZ4-compressed PVR flavour
# ---------------------------------------------------------------------------

PVR_MAGIC3 = 0x03525650        # b"PVR\x03"
PVR_MAGIC2 = 0x21525650        # b"PVR!"
KTX_MAGIC = 0xAB4B5458         # b"\xabKTX"
JETLZ4 = b"JETLZ4"

# "legacy" pixel-format ids shared by PVR2 and the low 32 bits of PVR3
PF_PVRTC1_2BPP_RGB = 0
PF_PVRTC1_2BPP_RGBA = 1
PF_PVRTC1_4BPP_RGB = 2
PF_PVRTC1_4BPP_RGBA = 3
PF_PVRTCII_2BPP = 4
PF_PVRTCII_4BPP = 5
PF_ETC1 = 6
PF_DXT1 = 7
PF_DXT2 = 8
PF_DXT3 = 9
PF_DXT4 = 10
PF_DXT5 = 11
PF_RGB24 = 12
PF_RGBA32 = 13
PF_RGB444 = 14
PF_RGB565 = 15
PF_RGBA4444 = 16
PF_RGBA8888 = 17
PF_ARGB8888 = 18
PF_RGB888 = 19
PF_BGR888 = 20
PF_ARGB4444 = 21
PF_RGBA5551 = 22
PF_BGRA8888 = 23  # wait: enum order varies; see note in decode_texture_pvr

PF_NAMES = {
    PF_PVRTC1_2BPP_RGB: "PVRTC 2bpp RGB",
    PF_PVRTC1_2BPP_RGBA: "PVRTC 2bpp RGBA",
    PF_PVRTC1_4BPP_RGB: "PVRTC 4bpp RGB",
    PF_PVRTC1_4BPP_RGBA: "PVRTC 4bpp RGBA",
    PF_ETC1: "ETC1",
    PF_DXT1: "DXT1",
    PF_DXT3: "DXT3",
    PF_DXT5: "DXT5",
    PF_RGB565: "RGB565",
    PF_RGBA4444: "RGBA4444",
    PF_RGBA8888: "RGBA8888",
    PF_ARGB8888: "ARGB8888",
    PF_RGB888: "RGB888",
    PF_BGR888: "BGR888",
    PF_BGRA8888: "BGRA8888",
    PF_RGBA5551: "RGBA5551",
}


class TexSurface:
    """One decoded image (biggest mip)."""
    __slots__ = ("width", "height", "rgba")

    def __init__(self, width, height, rgba):
        self.width = width
        self.height = height
        self.rgba = rgba


def parse_pvr_header(data):
    """Returns dict(head=v3|v2, width, height, mip_count, pixel_format,
    flags, meta_size, depth, num_faces) or None."""
    if len(data) < 52:
        return None
    if u32(data, 0) == PVR_MAGIC3:
        # v3: pixelFormat is 8 bytes; legacy id in low u32
        pf_id = u32(data, 8)
        return {
            "head": "v3", "width": u32(data, 28), "height": u32(data, 24),
            "depth": u32(data, 32), "faces": u32(data, 40),
            "mips": u32(data, 44), "meta_size": u32(data, 48),
            "pf": pf_id, "flags": u32(data, 4), "data_off": 52,
        }
    if u32(data, 4) == PVR_MAGIC2 or u32(data, 0) == PVR_MAGIC2:
        # v2: optional leading size u32 (52) then "PVR!"
        off = 4 if u32(data, 0) == PVR_MAGIC2 else 8
        return {
            "head": "v2", "width": u32(data, off + 20), "height": u32(data, off + 16),
            "depth": u32(data, off + 24), "faces": u32(data, off + 28),
            "mips": u32(data, off + 32), "meta_size": u32(data, off + 36),
            "pf": u32(data, off + 8), "flags": u32(data, off + 4),
            "data_off": off + 40,
        }
    return None


def pvr_mip_offsets(header, total_len):
    """Compute (offset,size) of each mip in a plain (uncompressed) PVR v2/v3."""
    h = header
    w, hh, mips = h["width"], h["height"], h["mips"]
    if mips == 0:
        mips = 1
    data_off = h["data_off"] + h["meta_size"]
    if data_off > total_len:
        data_off = h["data_off"]
    pf = h["pf"]
    bpp = pvr_bpp(pf)
    if bpp is None:
        return None
    out = []
    off = data_off
    for _ in range(mips):
        if w < 1:
            w = 1
        if hh < 1:
            hh = 1
        size = ((w + 3) // 4) * ((hh + 3) // 4) * 8 if pf == PF_ETC1 else \
            max(w, 8) * max(hh, 8) * bpp // 8 if pf in (0, 1, 2, 3) else \
            w * hh * bpp // 8
        if off + size > total_len:
            break
        out.append((off, size, w, hh))
        off += size
        w //= 2
        hh //= 2
    return out


def pvr_bpp(pf):
    if pf in (0, 1):
        return 2
    if pf in (2, 3):
        return 4
    if pf == PF_ETC1:
        return 4   # 4 bits/px -> bytes = w*h//2
    if pf in (PF_DXT1,):
        return 4
    if pf in (PF_DXT3, PF_DXT5):
        return 8
    if pf == PF_RGB565 or pf == PF_RGBA4444 or pf == PF_ARGB4444 or pf == PF_RGBA5551:
        return 16
    if pf in (PF_RGBA8888, PF_ARGB8888, PF_BGRA8888):
        return 32
    if pf in (PF_RGB888, PF_BGR888):
        return 24
    if pf in (PF_RGB24,):
        return 24
    if pf in (PF_RGBA32,):
        return 32
    return None


def extract_jetlz4(data, header):
    """Handle the 'JETLZ4' LZ4-compressed PVR flavour used by newer Asphalt.
    Reassembles the full image (all mips) like PIG2FBX.DecompressPVR."""
    mips = header["mips"] or 1
    data_off = header["data_off"]
    base = data_off + header["meta_size"]
    if base + 12 > len(data):
        return None
    if data[base:base + 6] != JETLZ4:
        return None
    pos = base + 6
    rd = lambda: (u32(data, pos), (pos := pos + 4))[0]
    try:
        data_size = rd()
    except Exception:
        return None
    entries = []
    for _ in range(mips):
        if pos + 12 > len(data):
            return None
        entries.append((u32(data, pos), u32(data, pos + 4), u32(data, pos + 8)))
        pos += 12
    # rebuild: 48-byte header w/ empty metadata + mip data back-to-back
    rebuilt = bytearray(header["data_off"])
    rebuilt[:min(len(rebuilt), len(data))] = data[:min(len(rebuilt), len(data))]
    out_off = header["data_off"]
    datas = []
    for (off, csz, usz) in entries:
        src = base + 6 + 4 + 12 * mips + off
        # fall back: src offset may be relative to data_off like PIG2FBX
        if src + csz > len(data):
            src = data_off + off
        if src + csz > len(data):
            return None
        try:
            block = lz4_decompress(data[src:src + csz], usz)
        except ValueError:
            return None
        datas.append(block)
    total = sum(len(b) for b in datas)
    rebuilt = bytearray(rebuilt[:header["data_off"]])
    for b in datas:
        rebuilt.extend(b)
    return bytes(rebuilt), header# ---------------------------------------------------------------------------
# ETC1 + PVRTC 2/4bpp + DXT block decoders
# (ported from Imagination Technologies' PVRTDecompress.cpp and the well-known
#  PVRTC algorithm descriptions; all output is RGBA, top-row first)
# ---------------------------------------------------------------------------

_ETC_MOD = (
    (2, 8, -2, -8), (5, 17, -5, -17), (9, 29, -9, -29), (13, 42, -13, -42),
    (18, 60, -18, -60), (24, 80, -24, -80), (33, 106, -33, -106), (47, 183, -47, -183),
)


def _clamp(v, lo=0, hi=255):
    return lo if v < lo else hi if v > hi else v


def decode_etc1(data, w, h):
    """ETC1 RGB (4 bpp, 8 bytes/4x4 block). Output RGBA (alpha=255)."""
    out = bytearray(w * h * 4)
    nw = max(w, 4)
    nh = max(h, 4)
    buf = bytearray(nw * nh * 4)
    for by in range(0, nh, 4):
        for bx in range(0, nw, 4):
            idx = ((by // 4) * (nw // 4) + (bx // 4)) * 8
            if idx + 8 > len(data):
                return bytes(out)
            top = u32(data, idx)
            bot = u32(data, idx + 4)
            flip = (top & 0x01000000) != 0
            diff = (top & 0x02000000) != 0
            mt1 = (top >> 29) & 7
            mt2 = (top >> 26) & 7
            if diff:
                b1 = (top >> 16) & 0xF8
                g1 = (top >> 8) & 0xF8
                r1 = top & 0xF8
                # sign-extended 3-bit diffs
                db = ((top >> 11) & 0x7)
                dg = ((top >> 3) & 0x7)
                dr = ((top << 5) & 0x7)
                db = db - 8 if db & 4 else db
                dg = dg - 8 if dg & 4 else dg
                dr = dr - 8 if dr & 4 else dr
                b2 = b1 + db
                g2 = g1 + dg
                r2 = r1 + dr
                r1 |= r1 >> 5
                g1 |= g1 >> 5
                b1 |= b1 >> 5
                r2 = (r2 << 3) | (r2 >> 2)
                g2 = (g2 << 3) | (g2 >> 2)
                b2 = (b2 << 3) | (b2 >> 2)
            else:
                b1 = (top >> 16) & 0xF0
                g1 = (top >> 8) & 0xF0
                r1 = top & 0xF0
                b2 = (top >> 12) & 0xF0
                g2 = (top >> 4) & 0xF0
                r2 = (top << 4) & 0xF0
                r1 |= r1 >> 4
                g1 |= g1 >> 4
                b1 |= b1 >> 4
                r2 |= r2 >> 4
                g2 |= g2 >> 4
                b2 |= b2 >> 4

            def mod_pixel(r, g, b, x, y, table):
                index = x * 4 + y
                msb = (bot << 1)
                if index < 8:
                    pi = ((bot >> (index + 24)) & 1) | ((msb >> (index + 8)) & 2)
                else:
                    pi = ((bot >> (index + 8)) & 1) | ((msb >> (index - 8)) & 2)
                m = _ETC_MOD[table][pi]
                return (r + m, g + m, b + m)

            for j in range(4):
                for k in range(4):
                    if not flip:  # 2x4 blocks side by side
                        if k < 2:
                            r, g, b = mod_pixel(r1, g1, b1, k, j, mt1)
                        else:
                            r, g, b = mod_pixel(r2, g2, b2, k, j, mt2)
                    else:  # 4x2 blocks stacked
                        if j < 2:
                            r, g, b = mod_pixel(r1, g1, b1, k, j, mt1)
                        else:
                            r, g, b = mod_pixel(r2, g2, b2, k, j, mt2)
                    px = (by + j) * nw + (bx + k)
                    o = px * 4
                    buf[o] = _clamp(r)
                    buf[o + 1] = _clamp(g)
                    buf[o + 2] = _clamp(b)
                    buf[o + 3] = 255
    # crop to (w,h)
    for y in range(h):
        src = y * nw * 4
        dst = y * w * 4
        out[dst:dst + w * 4] = buf[src:src + w * 4]
    return bytes(out)


def _get_color_a(cd):
    if cd & 0x8000:
        r = (cd & 0x7C00) >> 10
        g = (cd & 0x3E0) >> 5
        b = (cd & 0x1E) | ((cd & 0x1E) >> 4)
        a = 0xF
    else:
        r = ((cd & 0xF00) >> 7) | ((cd & 0xF00) >> 11)
        g = ((cd & 0xF0) >> 3) | ((cd & 0xF0) >> 7)
        b = ((cd & 0xE) << 1) | ((cd & 0xE) >> 2)
        a = (cd & 0x7000) >> 11
    return (r, g, b, a)


def _get_color_b(cd):
    if cd & 0x80000000:
        r = (cd & 0x7C000000) >> 26
        g = (cd & 0x3E00000) >> 21
        b = (cd & 0x1F0000) >> 16
        a = 0xF
    else:
        r = ((cd & 0xF000000) >> 23) | ((cd & 0xF000000) >> 27)
        g = ((cd & 0xF00000) >> 19) | ((cd & 0xF00000) >> 23)
        b = ((cd & 0xF0000) >> 15) | ((cd & 0xF0000) >> 19)
        a = (cd & 0x70000000) >> 27
    return (r, g, b, a)


def _interp_colors(P, Q, R, S, bpp):
    # returns list of (wordWidth*wordHeight) colors
    ww = 8 if bpp == 2 else 4
    hh = 4
    hP = [P[0], P[1], P[2], P[3]]
    hQ = [Q[0], Q[1], Q[2], Q[3]]
    hR = [R[0], R[1], R[2], R[3]]
    hS = [S[0], S[1], S[2], S[3]]
    QminusP = [hQ[i] - hP[i] for i in range(4)]
    SminusR = [hS[i] - hR[i] for i in range(4)]
    hP = [v * ww for v in hP]
    hR = [v * ww for v in hR]
    out = []
    if bpp == 2:
        for x in range(ww):
            result = [4 * v for v in hP]
            dY = [hR[i] - hP[i] for i in range(4)]
            for y in range(hh):
                out.append((
                    (result[0] >> 7) + (result[0] >> 2),
                    (result[1] >> 7) + (result[1] >> 2),
                    (result[2] >> 7) + (result[2] >> 2),
                    (result[3] >> 5) + (result[3] >> 1),
                ))
                for i in range(4):
                    result[i] += dY[i]
            for i in range(4):
                hP[i] += QminusP[i]
                hR[i] += SminusR[i]
    else:
        for y in range(hh):
            result = [4 * v for v in hP]
            dY = [hR[i] - hP[i] for i in range(4)]
            for x in range(ww):
                out.append((
                    (result[0] >> 6) + (result[0] >> 1),
                    (result[1] >> 6) + (result[1] >> 1),
                    (result[2] >> 6) + (result[2] >> 1),
                    (result[3] >> 4) + (result[3]),
                ))
                for i in range(4):
                    result[i] += dY[i]
            for i in range(4):
                hP[i] += QminusP[i]
                hR[i] += SminusR[i]
    return out


def _unpack_mods(word, ox, oy, bpp, mods, modes):
    """Fill mods[16][8] and modes[16][8] local tables (indexed [y][x])."""
    word_mod_mode = word & 1
    bits = (word >> 32) & 0xFFFFFFFF
    if bpp == 2:
        if word_mod_mode:
            if bits & 1:
                if bits & (1 << 20):
                    word_mod_mode = 3
                else:
                    word_mod_mode = 2
                if bits & (1 << 21):
                    bits |= (1 << 20)
                else:
                    bits &= ~(1 << 20)
            if bits & 0x2:
                bits |= 0x1
            else:
                bits &= ~0x1
            for y in range(4):
                for x in range(8):
                    modes[oy + y][ox + x] = word_mod_mode
                    if ((x ^ y) & 1) == 0:
                        mods[oy + y][ox + x] = bits & 3
                        bits >>= 2
        else:
            for y in range(4):
                for x in range(8):
                    modes[oy + y][ox + x] = 0
                    mods[oy + y][ox + x] = 3 if (bits & 1) else 0
                    bits >>= 1
    else:
        if word_mod_mode:
            for y in range(4):
                for x in range(4):
                    v = bits & 3
                    if v == 1:
                        v = 4
                    elif v == 2:
                        v = 14
                    elif v == 3:
                        v = 8
                    mods[oy + y][ox + x] = v
                    bits >>= 2
        else:
            for y in range(4):
                for x in range(4):
                    v = (bits & 3) * 3
                    if v > 3:
                        v -= 1
                    mods[oy + y][ox + x] = v
                    bits >>= 2


def _get_mod_val(mods, modes, x, y, bpp):
    if bpp == 2:
        rep = (0, 3, 5, 8)
        m = modes[x][y]
        if m == 0 or ((x ^ y) & 1) == 0:
            return rep[mods[x][y]]
        if m == 1:
            return (rep[mods[x][y - 1]] + rep[mods[x][y + 1]] +
                    rep[mods[x - 1][y]] + rep[mods[x + 1][y]] + 2) // 4
        if m == 2:
            return (rep[mods[x - 1][y]] + rep[mods[x + 1][y]] + 1) // 2
        return (rep[mods[x][y - 1]] + rep[mods[x][y + 1]] + 1) // 2
    return mods[x][y]


def _twiddle_uv(xs, ys, xp, yp):
    if ys < xs:
        mdim = ys
        mval = xp
    else:
        mdim = xs
        mval = yp
    tw = 0
    sbit = 1
    dbit = 1
    shift = 0
    while sbit < mdim:
        if yp & sbit:
            tw |= dbit
        if xp & sbit:
            tw |= (dbit << 1)
        sbit <<= 1
        dbit <<= 2
        shift += 1
    mval >>= shift
    tw |= (mval << (2 * shift))
    return tw


def decode_pvrtc(data, w, h, bpp):
    """PVRTC v1, 4bpp or 2bpp, RGBA output. data length must be >=
    max(w,8)*max(h,8)*bpp//8."""
    ww = 8 if bpp == 2 else 4
    hh = 4
    tw = max(w, (16 if bpp == 2 else 8))
    th = max(h, 8)
    nx = tw // ww
    ny = th // hh
    nwords = nx * ny
    words = []
    for i in range(nwords):
        o = i * 8
        if o + 8 > len(data):
            break
        words.append((u32(data, o), u32(data, o + 4)))
    out = bytearray(tw * th * 4)
    pix = bytearray(ww * hh * 4)
    for wy in range(-1, ny - 1):
        for wx in range(-1, nx - 1):
            Px = wx % nx
            Py = wy % ny
            Qx = (wx + 1) % nx
            Qy = Py
            Rx = Px
            Ry = (wy + 1) % ny
            Sx = Qx
            Sy = Ry

            def word_at(ix, iy):
                idx = _twiddle_uv(nx, ny, ix, iy)
                wi = idx * 2
                return words[wi] if wi < len(words) else (0, 0)
            P = word_at(Px, Py)
            Q = word_at(Qx, Qy)
            R = word_at(Rx, Ry)
            S = word_at(Sx, Sy)

            mods = [[0] * 8 for _ in range(16)]
            modes = [[0] * 8 for _ in range(16)]
            _unpack_mods(P, 0, 0, bpp, mods, modes)
            _unpack_mods(Q, ww, 0, bpp, mods, modes)
            _unpack_mods(R, 0, hh, bpp, mods, modes)
            _unpack_mods(S, ww, hh, bpp, mods, modes)

            ca = _interp_colors(_get_color_a(P[1]), _get_color_a(Q[1]),
                                _get_color_a(R[1]), _get_color_a(S[1]), bpp)
            cb = _interp_colors(_get_color_b(P[1]), _get_color_b(Q[1]),
                                _get_color_b(R[1]), _get_color_b(S[1]), bpp)

            for y in range(hh):
                for x in range(ww):
                    mod = _get_mod_val(mods, modes, x + ww // 2, y + hh // 2, bpp)
                    pa = False
                    if mod > 10:
                        pa = True
                        mod -= 10
                    i = y * ww + x
                    r = (ca[i][0] * (8 - mod) + cb[i][0] * mod) // 8
                    g = (ca[i][1] * (8 - mod) + cb[i][1] * mod) // 8
                    b = (ca[i][2] * (8 - mod) + cb[i][2] * mod) // 8
                    a = 0 if pa else (ca[i][3] * (8 - mod) + cb[i][3] * mod) // 8
                    pix[y * ww * 4 + x * 4] = _clamp(r)
                    pix[y * ww * 4 + x * 4 + 1] = _clamp(g)
                    pix[y * ww * 4 + x * 4 + 2] = _clamp(b)
                    pix[y * ww * 4 + x * 4 + 3] = _clamp(a)

            # map 4 quadrants into output
            def put(px_, py_, sx_, sy_, off):
                base = (py_ * tw + px_) * 4
                po = off
                for yy in range(sy_):
                    row_src = (yy * ww + sx_) * 4
                    row_dst = base + yy * tw * 4
                    out[row_dst:row_dst + (ww - sx_) * 4] = pix[row_src:row_src + (ww - sx_) * 4]
            # simpler: copy quadrant rectangles
            half_ww = ww // 2
            half_hh = hh // 2
            for yy in range(half_hh):
                for xx in range(half_ww):
                    # P quad (bottom-right of P word)
                    val = pix[(yy + half_hh) * ww * 4 + (xx + half_ww) * 4: (yy + half_hh) * ww * 4 + (xx + half_ww) * 4 + 4]
                    out[((Py * hh + yy + half_hh) * tw + Px * ww + xx + half_ww) * 4: ((Py * hh + yy + half_hh) * tw + Px * ww + xx + half_ww) * 4 + 4] = val
                    # Q
                    val = pix[(yy + half_hh) * ww * 4 + xx * 4: (yy + half_hh) * ww * 4 + xx * 4 + 4]
                    out[((Qy * hh + yy + half_hh) * tw + Qx * ww + xx) * 4: ((Qy * hh + yy + half_hh) * tw + Qx * ww + xx) * 4 + 4] = val
                    # R
                    val = pix[yy * ww * 4 + (xx + half_ww) * 4: yy * ww * 4 + (xx + half_ww) * 4 + 4]
                    out[((Ry * hh + yy) * tw + Rx * ww + xx + half_ww) * 4: ((Ry * hh + yy) * tw + Rx * ww + xx + half_ww) * 4 + 4] = val
                    # S
                    val = pix[yy * ww * 4 + xx * 4: yy * ww * 4 + xx * 4 + 4]
                    out[((Sy * hh + yy) * tw + Sx * ww + xx) * 4: ((Sy * hh + yy) * tw + Sx * ww + xx) * 4 + 4] = val
    # crop
    if tw != w or th != h:
        cropped = bytearray(w * h * 4)
        for y in range(h):
            cropped[y * w * 4:(y + 1) * w * 4] = out[y * tw * 4:y * tw * 4 + w * 4]
        out = cropped
    return bytes(out)


def decode_dxt1(data, w, h):
    out = bytearray(w * h * 4)
    nw = max(w, 4)
    nh = max(h, 4)
    for by in range(0, nh, 4):
        for bx in range(0, nw, 4):
            idx = ((by // 4) * (nw // 4) + (bx // 4)) * 8
            if idx + 8 > len(data):
                return bytes(out)
            c0 = u16(data, idx)
            c1 = u16(data, idx + 2)
            r0 = ((c0 >> 11) & 0x1F) * 255 // 31
            g0 = ((c0 >> 5) & 0x3F) * 255 // 63
            b0 = (c0 & 0x1F) * 255 // 31
            r1 = ((c1 >> 11) & 0x1F) * 255 // 31
            g1 = ((c1 >> 5) & 0x3F) * 255 // 63
            b1 = (c1 & 0x1F) * 255 // 31
            bits = u32(data, idx + 4)
            for j in range(4):
                for k in range(4):
                    code = (bits >> (2 * (j * 4 + k))) & 3
                    if c0 > c1:
                        pal = [(r0, g0, b0, 255), (r1, g1, b1, 255),
                               ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255),
                               ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255)]
                    else:
                        pal = [(r0, g0, b0, 255), (r1, g1, b1, 255),
                               ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
                               (0, 0, 0, 0)]
                    r, g, b, a = pal[code]
                    px = (by + j) * nw + (bx + k)
                    o = px * 4
                    out[o] = r
                    out[o + 1] = g
                    out[o + 2] = b
                    out[o + 3] = a
    # crop
    if nw != w or nh != h:
        cropped = bytearray(w * h * 4)
        for y in range(h):
            cropped[y * w * 4:(y + 1) * w * 4] = out[y * nw * 4:y * nw * 4 + w * 4]
        out = cropped
    return bytes(out)


def _decode_dxt_block(data, idx, w, h, out, nw, alpha_mode):
    """alpha_mode: 0=DXT1,1=DXT3,2=DXT5. Called per 4x4 block."""
    pass  # implemented below


def decode_dxt(data, w, h, mode):
    """mode: 'dxt1' | 'dxt3' | 'dxt5'"""
    out = bytearray(w * h * 4)
    nw = max(w, 4)
    nh = max(h, 4)
    bpp = 8 if mode != "dxt1" else 8
    per = 8
    for by in range(0, nh, 4):
        for bx in range(0, nw, 4):
            idx = ((by // 4) * (nw // 4) + (bx // 4)) * per
            if idx + 8 > len(data):
                return bytes(out)
            if mode == "dxt3":
                alpha_bits = data[idx:idx + 8]
                c0 = u16(data, idx + 8)
                c1 = u16(data, idx + 10)
                color_bits = u32(data, idx + 12)
            elif mode == "dxt5":
                a0 = data[idx]
                a1 = data[idx + 1]
                abits = data[idx + 2:idx + 8]
                c0 = u16(data, idx + 8)
                c1 = u16(data, idx + 10)
                color_bits = u32(data, idx + 12)
            else:
                c0 = u16(data, idx)
                c1 = u16(data, idx + 2)
                color_bits = u32(data, idx + 4)
            r0 = ((c0 >> 11) & 0x1F) * 255 // 31
            g0 = ((c0 >> 5) & 0x3F) * 255 // 63
            b0 = (c0 & 0x1F) * 255 // 31
            r1 = ((c1 >> 11) & 0x1F) * 255 // 31
            g1 = ((c1 >> 5) & 0x3F) * 255 // 63
            b1 = (c1 & 0x1F) * 255 // 31
            if c0 > c1:
                pal = [(r0, g0, b0), (r1, g1, b1),
                       ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3),
                       ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3)]
            else:
                pal = [(r0, g0, b0), (r1, g1, b1),
                       ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2), (0, 0, 0)]

            def alpha_for(j, k):
                apos = j * 4 + k
                if mode == "dxt3":
                    return ((alpha_bits[apos // 2] >> ((apos % 2) * 4)) & 0xF) * 17
                if mode == "dxt5":
                    al = (abits[apos * 3 // 8] >> (apos % 8)) | \
                         (abits[apos * 3 // 8 + 1] << (8 - apos % 8)) if apos * 3 % 8 <= 8 else 0
                    # proper 3-bit lookup
                    v = 0
                    bitpos = apos * 3
                    bytei = bitpos // 8
                    sh = bitpos % 8
                    if sh <= 5:
                        v = (abits[bytei] >> sh) & 7
                    else:
                        v = ((abits[bytei] >> sh) | (abits[bytei + 1] << (8 - sh))) & 7
                    if a0 > a1:
                        table = [a0, a1,
                                 (6 * a0 + 1 * a1) // 7, (5 * a0 + 2 * a1) // 7,
                                 (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                                 (2 * a0 + 5 * a1) // 7, (1 * a0 + 6 * a1) // 7]
                    else:
                        table = [a0, a1,
                                 (4 * a0 + 1 * a1) // 5, (3 * a0 + 2 * a1) // 5,
                                 (2 * a0 + 3 * a1) // 5, (1 * a0 + 4 * a1) // 5, 0, 255]
                    return table[v]
                return 255

            for j in range(4):
                for k in range(4):
                    code = (color_bits >> (2 * (j * 4 + k))) & 3
                    r, g, b = pal[code]
                    a = alpha_for(j, k) if mode != "dxt1" else (255 if (c0 > c1 or code < 3) else 0)
                    px = (by + j) * nw + (bx + k)
                    o = px * 4
                    out[o] = r
                    out[o + 1] = g
                    out[o + 2] = b
                    out[o + 3] = a
    if nw != w or nh != h:
        cropped = bytearray(w * h * 4)
        for y in range(h):
            cropped[y * w * 4:(y + 1) * w * 4] = out[y * nw * 4:y * nw * 4 + w * 4]
        out = cropped
    return bytes(out)


def decode_raw(pf, data, w, h):
    """Raw (uncompressed) formats -> RGBA."""
    n = w * h
    out = bytearray(n * 4)
    if pf == PF_RGB565:
        for i in range(n):
            o = i * 2
            v = u16(data, o)
            r = ((v >> 11) & 0x1F) * 255 // 31
            g = ((v >> 5) & 0x3F) * 255 // 63
            b = (v & 0x1F) * 255 // 31
            out[i * 4:i * 4 + 3] = bytes((r, g, b))
            out[i * 4 + 3] = 255
    elif pf == PF_RGBA4444:
        for i in range(n):
            o = i * 2
            v = u16(data, o)
            r = ((v >> 12) & 0xF) * 17
            g = ((v >> 8) & 0xF) * 17
            b = ((v >> 4) & 0xF) * 17
            a = (v & 0xF) * 17
            out[i * 4:i * 4 + 4] = bytes((r, g, b, a))
    elif pf == PF_RGBA5551:
        for i in range(n):
            o = i * 2
            v = u16(data, o)
            r = ((v >> 11) & 0x1F) * 255 // 31
            g = ((v >> 6) & 0x1F) * 255 // 31
            b = ((v >> 1) & 0x1F) * 255 // 31
            a = (v & 1) * 255
            out[i * 4:i * 4 + 4] = bytes((r, g, b, a))
    elif pf == PF_RGBA8888:
        out[:] = data[:n * 4]
    elif pf == PF_ARGB8888:
        for i in range(n):
            o = i * 4
            a, r, g, b = data[o], data[o + 1], data[o + 2], data[o + 3]
            out[i * 4:i * 4 + 4] = bytes((r, g, b, a))
    elif pf == PF_BGRA8888:
        for i in range(n):
            o = i * 4
            b_, g, r, a = data[o], data[o + 1], data[o + 2], data[o + 3]
            out[i * 4:i * 4 + 4] = bytes((r, g, b_, a))
    elif pf in (PF_RGB888, PF_BGR888, PF_RGB24):
        for i in range(n):
            o = i * 3
            if pf == PF_BGR888:
                b_, g, r = data[o], data[o + 1], data[o + 2]
            else:
                r, g, b_ = data[o], data[o + 1], data[o + 2]
            out[i * 4:i * 4 + 3] = bytes((r, g, b_))
            out[i * 4 + 3] = 255
    else:
        return None
    return bytes(out)# ---------------------------------------------------------------------------
# texture decode -> PNG
# ---------------------------------------------------------------------------

def decode_texture_file(path, log=print):
    """Decode a texture file (PVR v3, PVR v2, KTX, TGA, JETLZ4-pvr, raw)
    into a TexSurface. Returns None if unrecognized."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        log("    ! cannot read %s: %s" % (path, e))
        return None

    hdr = parse_pvr_header(data)
    if hdr:
        # JETLZ4 check (only for v3; v2 pvr from PIG2FBX used 44-byte layout)
        if hdr["head"] == "v3":
            jet = extract_jetlz4(data, hdr)
            if jet:
                data, hdr = jet
        pf = hdr["pf"]
        w, hh = hdr["width"], hdr["height"]
        offs = pvr_mip_offsets(hdr, len(data))
        if not offs:
            log("    ! unsupported PVR pixel format id %d (%s)" % (pf, PF_NAMES.get(pf, "?")))
            return None
        off, size, mw, mh = offs[0]
        pixdata = data[off:off + size]
        rgba = None
        if pf == PF_ETC1:
            rgba = decode_etc1(pixdata, mw, mh)
        elif pf in (PF_PVRTC1_4BPP_RGB, PF_PVRTC1_4BPP_RGBA):
            rgba = decode_pvrtc(pixdata, mw, mh, 4)
        elif pf in (PF_PVRTC1_2BPP_RGB, PF_PVRTC1_2BPP_RGBA):
            rgba = decode_pvrtc(pixdata, mw, mh, 2)
        elif pf == PF_DXT1:
            rgba = decode_dxt(pixdata, mw, mh, "dxt1")
        elif pf in (PF_DXT3,):
            rgba = decode_dxt(pixdata, mw, mh, "dxt3")
        elif pf in (PF_DXT5,):
            rgba = decode_dxt(pixdata, mw, mh, "dxt5")
        else:
            rgba = decode_raw(pf, pixdata, mw, mh)
        if rgba is None:
            log("    ! unsupported PVR pixel format id %d (%s)" % (pf, PF_NAMES.get(pf, "?")))
            return None
        return TexSurface(mw, mh, rgba)

    # KTX
    if u32(data, 0) == KTX_MAGIC:
        try:
            glType = u32(data, 4)
            glTypeSize = u32(data, 8)
            glFormat = u32(data, 12)
            glInternalFormat = u32(data, 16)
            pixelWidth = u32(data, 28)
            pixelHeight = u32(data, 32)
            numMips = u32(data, 40)
            # skip key/value data
            kvd = u32(data, 48)
            off = 52 + kvd
            for _ in range(u32(data, 44) - 1):  # array elements
                off += u32(data, off)
                off += u32(data, off)
            size = u32(data, off)
            off += 4
            pixdata = data[off:off + size]
            if glInternalFormat == 0x8D64:  # ETC1
                rgba = decode_etc1(pixdata, pixelWidth, pixelHeight)
            elif glInternalFormat in (0x8D65,):  # ETC2 RGB (approx: ETC1)
                rgba = decode_etc1(pixdata, pixelWidth, pixelHeight)
            elif glInternalFormat == 0x83F0:  # COMPRESSED_RGB_S3TC_DXT1
                rgba = decode_dxt(pixdata, pixelWidth, pixelHeight, "dxt1")
            elif glInternalFormat == 0x83F2:  # DXT3
                rgba = decode_dxt(pixdata, pixelWidth, pixelHeight, "dxt3")
            elif glInternalFormat == 0x83F3:  # DXT5
                rgba = decode_dxt(pixdata, pixelWidth, pixelHeight, "dxt5")
            else:
                log("    ! unsupported KTX internal format 0x%X" % glInternalFormat)
                return None
            return TexSurface(pixelWidth, pixelHeight, rgba)
        except Exception as e:
            log("    ! KTX parse error: %s" % e)
            return None

    # Raw TGA (uncompressed 24/32-bit)
    if len(data) > 18 and data[1] == 0 and data[2] == 0:  # uncompressed
        try:
            w = u16(data, 12)
            h = u16(data, 14)
            bpp = data[16]
            if bpp in (24, 32):
                off = 18 + data[0]
                tblen = 0
                if data[0] > 0:
                    tblen = data[0] * 4
                off = 18 + data[0] + tblen
                bpr = w * (bpp // 8)
                if off + bpr * h <= len(data):
                    raw = data[off:off + bpr * h]
                    rgba = bytearray(w * h * 4)
                    bpp8 = bpp // 8
                    for y in range(h):
                        row = raw[y * bpr:(y + 1) * bpr]
                        for x in range(w):
                            o = x * bpp8
                            if bpp == 32:
                                b_, g, r, a = row[o], row[o + 1], row[o + 2], row[o + 3]
                            else:
                                b_, g, r = row[o], row[o + 1], row[o + 2]
                                a = 255
                            rgba[((h - 1 - y) * w + x) * 4:((h - 1 - y) * w + x) * 4 + 4] = bytes((r, g, b_, a))
                    return TexSurface(w, h, bytes(rgba))
        except Exception:
            pass

    # raw .tga/.png/.jpg fallback: leave as-is (copy), return None
    log("    ! unrecognized texture format: %s" % path)
    return None


# ---------------------------------------------------------------------------
# PIG model parser
# ---------------------------------------------------------------------------

class PIGMesh:
    __slots__ = ("name", "lod", "position", "scale", "vertex_count",
                 "vertices", "normals", "uv0", "uv1",
                 "indices", "material", "material_id", "node_id")

    def __init__(self):
        self.name = ""
        self.lod = 0
        self.position = (0.0, 0.0, 0.0)
        self.scale = (1.0, 1.0, 1.0)
        self.vertex_count = 0
        self.vertices = None
        self.normals = None
        self.uv0 = None
        self.uv1 = None
        self.indices = None
        self.material = ""
        self.material_id = -1
        self.node_id = -1


class PIGObject:
    __slots__ = ("node_id", "meshes")

    def __init__(self, node_id):
        self.node_id = node_id
        self.meshes = []


class PIGNode:
    __slots__ = ("name", "parent", "position", "rotation", "scale")

    def __init__(self):
        self.name = ""
        self.parent = -1
        self.position = (0.0, 0.0, 0.0)
        self.rotation = (0.0, 0.0, 0.0, 1.0)
        self.scale = (1.0, 1.0, 1.0)


class PIGMaterial:
    __slots__ = ("name", "diffuse", "normal", "diffuse_name", "normal_name",
                 "diffuse_file", "normal_file")

    def __init__(self, name):
        self.name = name
        self.diffuse = None
        self.normal = None
        self.diffuse_name = None
        self.normal_name = None
        self.diffuse_file = None
        self.normal_file = None


class PIGModel:
    def __init__(self):
        self.nodes = []
        self.objects = []
        self.materials = []
        self.textures = {}  # name -> filename found
        self.tex_list = []      # [(name, resolved_filename)]
        self.tex_ids = {}       # name -> index into tex_list
        self.path = ""


def _fvb_component_size(vertex_count, bytes_per_vertex):
    """Replicates PIG2FBX's align-probe to decide if a vertex component chunk
    stores 16-bit shorts or 32-bit floats: it reads the 2-byte alignment
    value that precedes the chunk and compares with the predicted value."""
    # predicted align as computed in PIG2FBX
    predicted = (16 - ((vertex_count * bytes_per_vertex) % 16) - 2) & 0xFFFF
    return predicted


def parse_pig(path, log=print):
    with open(path, "rb") as f:
        data = f.read()
    model = PIGModel()
    model.path = path
    pos = 0

    marker = u32(data, pos)
    if marker != 0x64:
        log("! not a PIG file (bad marker 0x%08X at offset 0)" % marker)
        return None
    pos += 4
    node_count = u16(data, pos)
    pos += 2
    log("nodes: %d" % node_count)

    for n in range(node_count):
        pos += 4  # marker 0x64
        pos, name = read_str(data, pos)
        pos += 1  # nbyte
        parent = i16(data, pos)
        pos += 2
        p = (f32(data, pos), f32(data, pos + 4), f32(data, pos + 8))
        pos += 12
        q = (f32(data, pos), f32(data, pos + 4), f32(data, pos + 8), f32(data, pos + 12))
        pos += 16
        s = (f32(data, pos), f32(data, pos + 4), f32(data, pos + 8))
        pos += 12
        pos += 4 + 2  # afloat (4) + ashort (2)
        nd = PIGNode()
        nd.name = name
        nd.parent = parent
        nd.position = p
        nd.rotation = q
        nd.scale = s
        model.nodes.append(nd)

    pos += 1  # abyte
    object_count = u16(data, pos)
    pos += 2
    log("objects: %d" % object_count)

    for o in range(object_count):
        pos += 4  # marker
        node_id = i32(data, pos)
        pos += 4
        lod_count = u16(data, pos)
        pos += 2
        obj = PIGObject(node_id)
        for lod in range(lod_count):
            lod_num = data[pos]
            pos += 1
            pos += 4  # marker
            edata = i16(data, pos)
            pos += 2
            pos += 24  # bounding box
            mesh_count = u16(data, pos)
            pos += 2
            for m in range(mesh_count):
                pos += 4  # marker
                bitflags = u32(data, pos)
                pos += 4
                fvf_code = i32(data, pos)
                pos += 4
                pos += 12  # mpivot
                if bitflags & 1:
                    mp = (f32(data, pos), f32(data, pos + 4), f32(data, pos + 8))
                    ms = (f32(data, pos + 12), f32(data, pos + 16), f32(data, pos + 20))
                    pos += 24
                else:
                    mp = (0.0, 0.0, 0.0)
                    ms = (1.0, 1.0, 1.0)
                vcount = u16(data, pos)
                pos += 2
                icount = i32(data, pos)
                pos += 4
                pos, mat_name = read_str(data, pos)
                tex_count = i16(data, pos)
                pos += 2
                mat = PIGMaterial(mat_name)
                for t in range(tex_count):
                    pos, tname = read_str(data, pos)
                    if tname:
                        if t == 0:
                            mat.diffuse = tname
                        elif t == 2:
                            mat.normal = tname
                        model.textures.setdefault(tname, None)
                # material dedup
                existing = next((i for i, mm in enumerate(model.materials) if mm.name == mat_name), None)
                if existing is None:
                    model.materials.append(mat)
                    mat_id = len(model.materials) - 1
                else:
                    # merge texture refs
                    em = model.materials[existing]
                    if mat.diffuse and not em.diffuse:
                        em.diffuse = mat.diffuse
                    if mat.normal and not em.normal:
                        em.normal = mat.normal
                    mat_id = existing

                pos += 1  # abyte
                buffer_size = i32(data, pos)
                pos += 4
                if buffer_size == 0:
                    csize = i32(data, pos)
                    usize = i32(data, pos + 4)
                    pos += 8
                    if csize < 0 or csize > len(data) - pos:
                        log("  ! bad compressed geometry size %d at obj %d lod %d mesh %d" % (csize, o, lod, m))
                        return None
                    try:
                        geobuf = lz4_decompress(data[pos:pos + csize], usize)
                    except ValueError as e:
                        log("  ! LZ4 geometry decompress failed: %s" % e)
                        return None
                    pos += csize
                else:
                    if buffer_size < 0 or buffer_size > len(data) - pos:
                        log("  ! bad geometry buffer size %d at obj %d lod %d mesh %d" % (buffer_size, o, lod, m))
                        return None
                    geobuf = data[pos:pos + buffer_size]
                    pos += buffer_size

                # ---- parse vertex buffer ----
                mesh = PIGMesh()
                mesh.name = mat_name
                mesh.lod = lod_num
                mesh.position = mp
                mesh.scale = ms
                mesh.vertex_count = vcount
                mesh.material = mat_name
                mesh.material_id = mat_id
                mesh.node_id = node_id

                gp = 0

                def g_align():
                    nonlocal gp
                    if gp + 2 > len(geobuf):
                        return 0
                    a = u16(geobuf, gp)
                    gp += 2 + a
                    return a

                def probe16(gp, bytecount, vcount):
                    """True if a chunk of size vcount*bytecount followed by an
                    alignment value that matches the 16-bit prediction."""
                    if gp + vcount * bytecount + 2 > len(geobuf):
                        return False
                    predicted = (16 - ((vcount * bytecount) % 16) - 2) & 0xFFFF
                    actual = u16(geobuf, gp + vcount * bytecount)
                    return predicted == actual

                if fvf_code & 1:
                    g_align()
                    if probe16(gp, 8, vcount):
                        verts = []
                        for v in range(vcount):
                            x = i16(geobuf, gp) / 32767.0
                            y = i16(geobuf, gp + 2) / 32767.0
                            z = i16(geobuf, gp + 4) / 32767.0
                            gp += 8
                            verts.extend((x, y, z))
                        mesh.vertices = verts
                    else:
                        verts = []
                        for v in range(vcount):
                            x = f32(geobuf, gp)
                            y = f32(geobuf, gp + 4)
                            z = f32(geobuf, gp + 8)
                            gp += 12
                            verts.extend((x, y, z))
                        mesh.vertices = verts

                if fvf_code & 2:
                    g_align()
                    if mesh.vertices is not None:
                        norms = []
                        for v in range(vcount):
                            x = struct.unpack_from("<b", geobuf, gp)[0] / 127.0
                            y = struct.unpack_from("<b", geobuf, gp + 1)[0] / 127.0
                            z = struct.unpack_from("<b", geobuf, gp + 2)[0] / 127.0
                            gp += 4
                            norms.extend((x, y, z))
                        mesh.normals = norms

                for flag, step in ((4, 4), (8, 4), (16, 4), (32, 4)):
                    if fvf_code & flag:
                        g_align()
                        gp += vcount * step
                if fvf_code & 64:
                    g_align()
                    gp += vcount * 4
                if fvf_code & 128:
                    g_align()
                    if probe16(gp, 4, vcount):
                        uvs = []
                        for v in range(vcount):
                            u = i16(geobuf, gp) / 32767.0
                            vv = i16(geobuf, gp + 2) / 32767.0
                            gp += 4
                            uvs.extend((u, 1.0 - vv))
                        mesh.uv0 = uvs
                    else:
                        uvs = []
                        for v in range(vcount):
                            u = f32(geobuf, gp)
                            vv = f32(geobuf, gp + 4)
                            gp += 8
                            uvs.extend((u, 1.0 - vv))
                        mesh.uv0 = uvs
                if fvf_code & 256:
                    g_align()
                    if probe16(gp, 4, vcount):
                        uvs = []
                        for v in range(vcount):
                            u = i16(geobuf, gp) / 32767.0
                            vv = i16(geobuf, gp + 2) / 32767.0
                            gp += 4
                            uvs.extend((u, 1.0 - vv))
                        mesh.uv1 = uvs
                    else:
                        uvs = []
                        for v in range(vcount):
                            u = f32(geobuf, gp)
                            vv = f32(geobuf, gp + 4)
                            gp += 8
                            uvs.extend((u, 1.0 - vv))
                        mesh.uv1 = uvs
                if fvf_code & 512:
                    g_align()
                    pred = (16 - ((vcount * 4) % 16) - 2) & 0xFFFF
                    if gp + vcount * 4 + 2 <= len(geobuf):
                        if u16(geobuf, gp + vcount * 4) == pred:
                            gp += vcount * 4
                        else:
                            gp += vcount * 4 * 2
                if fvf_code & 1024:
                    g_align()
                    gp += vcount * 8

                # index buffer: last icount*2 bytes (PIG2FBX failsafe)
                gp = len(geobuf) - icount * 2
                if gp < 0:
                    log("  ! bad index count %d" % icount)
                    return None
                idx = []
                for i in range(icount):
                    idx.append(u16(geobuf, gp + i * 2))
                mesh.indices = idx
                obj.meshes.append(mesh)

                # extra data (edata)
                for e in range(edata):
                    if pos + 8 > len(data):
                        break
                    s1 = i16(data, pos)
                    s2 = i16(data, pos + 2)
                    esize = i32(data, pos + 4)
                    pos += 8
                    if esize == 0:
                        if pos + 8 <= len(data):
                            pos += 8  # compressed size + uncompressed size
                            pos += i32(data, pos - 4)  # compressed bytes  (match C#: reads csize from the two ints)
                    else:
                        pos += esize
        model.objects.append(obj)

    # resolve texture filenames by searching
    search_root = os.path.dirname(os.path.abspath(path))
    candidates = []
    for name in model.textures:
        found = find_texture(name, search_root)
        model.textures[name] = found
        model.tex_list.append((name, found))
        model.tex_ids[name] = len(model.tex_list) - 1
        if found:
            candidates.append((name, found))
    # fill material pointers
    for mat in model.materials:
        if mat.diffuse:
            mat.diffuse_name = mat.diffuse
            f = model.textures.get(mat.diffuse, None)
            mat.diffuse_file = f if f else None
        if mat.normal:
            mat.normal_name = mat.normal
            f = model.textures.get(mat.normal, None)
            mat.normal_file = f if f else None
    return model


TEXTURE_EXTS = (".tga", ".png", ".jpg", ".jpeg", ".pvr", ".ktx", ".bmp")


def find_texture(name, root):
    """Search for texture 'name' (case-insensitive, any supported ext) near
    the pig: same folder, textures/ subfolders, and up to 2 levels up."""
    base_l = os.path.splitext(name)[0].lower()
    dirs = [root]
    for sub in ("textures", "tex", "textures_neon", "textures_neon_32"):
        p = os.path.join(root, sub)
        if os.path.isdir(p):
            dirs.append(p)
    up = os.path.dirname(root)
    for _ in range(2):
        if not up or up == root:
            break
        dirs.append(up)
        p = os.path.join(up, "textures")
        if os.path.isdir(p):
            dirs.append(p)
        root = up
        up = os.path.dirname(root)

    seen = set()
    for d in dirs:
        if d in seen:
            continue
        seen.add(d)
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        low = {}
        for e in entries:
            le = e.lower()
            low.setdefault(le, os.path.join(d, e))
        for ext in TEXTURE_EXTS:
            key = base_l + ext
            if key in low:
                return low[key]
            # also allow the exact name (with its own extension) to match
            key2 = name.lower()
            if key2 in low:
                return low[key2]
    return None# ---------------------------------------------------------------------------
# Exporters: OBJ (+MTL) and ASCII FBX (2020-ish style, same shape as PIG2FBX)
# ---------------------------------------------------------------------------

def _fmt(v):
    """Locale-safe number formatting."""
    if isinstance(v, float):
        r = repr(v)
        return r
    return str(v)


def _split_line(s, width=2048):
    """FBX parsers prefer lines not too long; break at commas like PIG2FBX."""
    out = s
    pos = 0
    while pos * width + width < len(out):
        cut = out.index(",", pos * width + width) if "," in out[pos * width + width:] else len(out)
        if cut < 0 or cut >= len(out):
            break
        out = out[:cut + 1] + "\n\t\t\t" + out[cut + 1:]
        pos += 1
    return out


def quat_to_matrix(q):
    """Quaternion (x,y,z,w) -> 3x3 rotation matrix (row-major)."""
    x, y, z, w = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def export_obj(model, out_stem, out_dir, log=print, mtl_rel_dir="textures"):
    """Write <out_stem>.obj + <out_stem>.mtl in out_dir."""
    base = os.path.basename(out_stem)
    obj_path = os.path.join(out_dir, base + ".obj")
    mtl_path = os.path.join(out_dir, base + ".mtl")
    tex_rel = os.path.relpath(mtl_rel_dir, out_dir) if os.path.isabs(mtl_rel_dir) else mtl_rel_dir

    # ---- MTL ----
    used_tx = set()
    with open(mtl_path, "w") as mtl:
        mtl.write("# Material file for %s.obj\n" % base)
        for mm in model.materials:
            mtl.write("\nnewmtl %s\n" % _sanitize_name(mm.name))
            mtl.write("Kd 0.8 0.8 0.8\nKs 0.2 0.2 0.2\nNs 40\n")
            if getattr(mm, "diffuse_file", None):
                fn = os.path.basename(mm.diffuse_file)
                mtl.write("map_Kd %s\n" % fn)
                used_tx.add(fn)
            if getattr(mm, "normal_file", None):
                fn = os.path.basename(mm.normal_file)
                mtl.write("map_Bump %s\n" % fn)
                used_tx.add(fn)

    # ---- OBJ ----
    vi = 1
    with open(obj_path, "w") as f:
        f.write("# Gameloft PIG -> OBJ, https://github.com/ethan-v0b2/GL-Xtractor (2026 @ ethan)\n")
        f.write("mtllib %s.mtl\n" % base)
        for obj in model.objects:
            node = model.nodes[obj.node_id] if obj.node_id < len(model.nodes) else None
            for mesh in obj.meshes:
                f.write("\no %s_%s_LOD%d\n" % (_sanitize_name(node.name if node else "node"),
                                               _sanitize_name(mesh.material), mesh.lod))
                verts = mesh.vertices
                base_i = vi - 1
                for v in range(mesh.vertex_count):
                    x = verts[v * 3]
                    y = verts[v * 3 + 1]
                    z = verts[v * 3 + 2]
                    f.write("v %s %s %s\n" % (_fmt(x), _fmt(y), _fmt(z)))
                    vi += 1
                if mesh.normals:
                    f.write("# normals\n")
                    for n in range(mesh.vertex_count):
                        x = mesh.normals[n * 3]
                        y = mesh.normals[n * 3 + 1]
                        z = mesh.normals[n * 3 + 2]
                        f.write("vn %s %s %s\n" % (_fmt(x), _fmt(y), _fmt(z)))
                base_vi = vi - 1
                if mesh.uv0:
                    for n in range(mesh.vertex_count):
                        f.write("vt %s %s\n" % (_fmt(mesh.uv0[n * 2]), _fmt(mesh.uv0[n * 2 + 1])))
                f.write("usemtl %s\n" % _sanitize_name(mesh.material))
                f.write("s off\n")
                for i in range(0, len(mesh.indices), 3):
                    a = mesh.indices[i] + base_i
                    b = mesh.indices[i + 1] + base_i
                    c = mesh.indices[i + 2] + base_i
                    f.write("f %d %d %d\n" % (a, b, c))
    log("  wrote %s" % obj_path)
    log("  wrote %s" % mtl_path)
    return used_tx


def _sanitize_name(s):
    out = []
    for ch in s or "mat":
        if ch.isalnum() or ch in "_-.":
            out.append(ch)
        else:
            out.append("_")
    r = "".join(out)
    return r if r else "mat"


def export_fbx(model, out_stem, out_dir, log=print):
    """Write ASCII FBX, hierarchy preserved (same structure as PIG2FBX)."""
    path = os.path.join(out_dir, os.path.basename(out_stem) + ".fbx")
    lines = []
    A = lines.append
    A("; FBX 7.1.0 project file")
    A("; Generated by GLXtractor (https://github.com/ethan-v0b2/GL-Xtractor)")
    A("FBXHeaderExtension:  {")
    A("\tFBXHeaderVersion: 1003")
    A("\tFBXVersion: 7100")
    A("\tCreationTimeStamp:  {")
    A("\t\tVersion: 1000")
    A("\t\tYear: 2026")
    A("\t\tMonth: 1")
    A("\t\tDay: 1")
    A("\t\tHour: 0")
    A("\t\tMinute: 0")
    A("\t\tSecond: 0")
    A("\t\tMillisecond: 0")
    A("\t}")
    A("\tCreator: \"pig2obj.py\"")
    A("}")
    A("")
    A("GlobalSettings:  {")
    A("\tVersion: 1000")
    A("\tProperties70:  {")
    A("\t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",2")
    A("\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1")
    A("\t\tP: \"FrontAxis\", \"int\", \"Integer\", \"\",1")
    A("\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",-1")
    A("\t\tP: \"CoordAxis\", \"int\", \"Integer\", \"\",0")
    A("\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1")
    A("\t\tP: \"OriginalUpAxis\", \"int\", \"Integer\", \"\",2")
    A("\t\tP: \"OriginalUpAxisSign\", \"int\", \"Integer\", \"\",1")
    A("\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1")
    A("\t\tP: \"OriginalUnitScaleFactor\", \"double\", \"Number\", \"\",1")
    A("\t}")
    A("}")
    A("")
    A("Documents:  {")
    A("\tCount: 1")
    A("\tDocument: 1234567890, \"\", \"Scene\" {")
    A("\t\tProperties70:  {")
    A("\t\t\tP: \"SourceObject\", \"object\", \"\", \"\"")
    A("\t\t\tP: \"ActiveAnimStackName\", \"KString\", \"\", \"\", \"\"")
    A("\t\t}")
    A("\t\tRootNode: 0")
    A("\t}")
    A("}")
    A("")
    A("References:  {")
    A("}")
    A("")

    n_nodes = len(model.nodes)
    n_meshes = sum(len(o.meshes) for o in model.objects)
    A("Definitions:  {")
    A("\tVersion: 100")
    A("\tObjectType: \"GlobalSettings\" {")
    A("\t\tCount: 1")
    A("\t}")
    A("\tObjectType: \"Model\" {")
    A("\t\tCount: %d" % (n_nodes + n_meshes))
    A("\t}")
    A("\tObjectType: \"Geometry\" {")
    A("\t\tCount: %d" % n_meshes)
    A("\t}")
    A("\tObjectType: \"Material\" {")
    A("\t\tCount: %d" % len(model.materials))
    A("\t}")
    A("\tObjectType: \"Texture\" {")
    A("\t\tCount: %d" % len(model.tex_list))
    A("\t}")
    A("\tObjectType: \"Video\" {")
    A("\t\tCount: %d" % len(model.tex_list))
    A("\t}")
    A("}")
    A("")
    A("Objects:  {")

    conns = []
    # --- node models ---
    for i, nd in enumerate(model.nodes):
        nid = 10000 + i
        # euler from quaternion (same formula as PIG2FBX)
        x, y, z, w = nd.rotation
        sqx, sqy, sqz, sqw = x * x, y * y, z * z, w * w
        unit = sqx + sqy + sqz + sqw
        test = -(x * z + y * w)
        if test > 0.4999 * unit:
            rx = -2 * math.atan2(x, w)
            ry = math.pi * 0.5
            rz = 0.0
        elif test < -0.4999 * unit:
            rx = -2 * math.atan2(x, w)
            ry = -math.pi * 0.5
            rz = 0.0
        else:
            rx = math.atan2(2 * (y * z - x * w), -sqx - sqy + sqz + sqw)
            ry = math.asin(2 * test / unit)
            rz = math.atan2(2 * (x * y - z * w), sqx - sqy - sqz + sqw)
        e = (rx * 180 / math.pi, ry * 180 / math.pi, rz * 180 / math.pi)
        p = nd.position
        s = nd.scale
        parent = 10000 + nd.parent if 0 <= nd.parent < len(model.nodes) else 0
        conns.append("\tC: \"OO\",%d,%d" % (nid, parent))
        A("\tModel: %d, \"Model::%s\", \"Null\" {" % (nid, _sanitize_name(nd.name)))
        A("\t\tVersion: 232")
        A("\t\tProperties70:  {")
        A("\t\t\tP: \"InheritType\", \"enum\", \"\", \"\",1")
        A("\t\t\tP: \"ScalingMax\", \"Vector3D\", \"Vector\", \"\",0,0,0")
        A("\t\t\tP: \"DefaultAttributeIndex\", \"int\", \"Integer\", \"\",0")
        A("\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",%s,%s,%s" % (_fmt(p[0]), _fmt(p[1]), _fmt(p[2])))
        A("\t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",%s,%s,%s" % (_fmt(e[0]), _fmt(e[1]), _fmt(e[2])))
        A("\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",%s,%s,%s" % (_fmt(s[0]), _fmt(s[1]), _fmt(s[2])))
        A("\t\t\tP: \"MaxHandle\", \"int\", \"Integer\", \"UH\",%d" % (i + 2))
        A("\t\t}")
        A("\t\tShading: T")
        A("\t\tCulling: \"CullingOff\"")
        A("\t}")

    # --- meshes ---
    mi = 0
    for oi, obj in enumerate(model.objects):
        for mesh in obj.meshes:
            node = model.nodes[obj.node_id] if obj.node_id < len(model.nodes) else None
            m_name = (node.name if node else "node") + "_" + mesh.material + "_LOD%d" % mesh.lod
            meshid = 20000 + mi
            gid = 30000 + mi
            matid = (mesh.material_id if mesh.material_id >= 0 else 0) + 40000
            conns.append("\tC: \"OO\",%d,%d" % (meshid, 10000 + obj.node_id))
            conns.append("\tC: \"OO\",%d,%d" % (gid, meshid))
            conns.append("\tC: \"OO\",%d,%d" % (matid, meshid))
            # geometry
            A("\tGeometry: %d, \"Geometry::\", \"Mesh\" {" % gid)
            A("\t\tVertices: *%d {" % len(mesh.vertices))
            A("\t\t\ta: " + _split_line(",".join(_fmt(v) for v in mesh.vertices)))
            A("\t\t}")
            A("\t\tPolygonVertexIndex: *%d {" % len(mesh.indices))
            idxs = []
            for f_ in range(0, len(mesh.indices), 3):
                idxs.append(str(mesh.indices[f_]))
                idxs.append(str(mesh.indices[f_ + 1]))
                idxs.append(str(-mesh.indices[f_ + 2] - 1))
            A("\t\t\ta: " + _split_line(",".join(idxs)))
            A("\t\t}")
            A("\t\tGeometryVersion: 124")
            if mesh.normals:
                A("\t\tLayerElementNormal: 0 {")
                A("\t\t\tVersion: 101")
                A("\t\t\tName: \"\"")
                A("\t\t\tMappingInformationType: \"ByVertice\"")
                A("\t\t\tReferenceInformationType: \"Direct\"")
                A("\t\t\tNormals: *%d {" % len(mesh.normals))
                A("\t\t\t\ta: " + _split_line(",".join(_fmt(v) for v in mesh.normals)))
                A("\t\t\t}")
                A("\t\t}")
            if mesh.uv0:
                A("\t\tLayerElementUV: 0 {")
                A("\t\t\tVersion: 101")
                A("\t\t\tName: \"UVChannel_1\"")
                A("\t\t\tMappingInformationType: \"ByVertice\"")
                A("\t\t\tReferenceInformationType: \"Direct\"")
                A("\t\t\tUV: *%d {" % len(mesh.uv0))
                A("\t\t\t\ta: " + _split_line(",".join(_fmt(v) for v in mesh.uv0)))
                A("\t\t\t}")
                A("\t\t}")
            A("\t\tLayerElementMaterial: 0 {")
            A("\t\t\tVersion: 101")
            A("\t\t\tName: \"\"")
            A("\t\t\tMappingInformationType: \"AllSame\"")
            A("\t\t\tReferenceInformationType: \"IndexToDirect\"")
            A("\t\t\tMaterials: *1 {")
            A("\t\t\t\t0")
            A("\t\t\t}")
            A("\t\t}")
            A("\t\tLayer: 0 {")
            A("\t\t\tVersion: 100")
            if mesh.normals:
                A("\t\t\tLayerElement:  {")
                A("\t\t\t\tType: \"LayerElementNormal\"")
                A("\t\t\t\tTypedIndex: 0")
                A("\t\t\t}")
            A("\t\t\tLayerElement:  {")
            A("\t\t\t\tType: \"LayerElementMaterial\"")
            A("\t\t\t\tTypedIndex: 0")
            A("\t\t\t}")
            if mesh.uv0:
                A("\t\t\tLayerElement:  {")
                A("\t\t\t\tType: \"LayerElementUV\"")
                A("\t\t\t\tTypedIndex: 0")
                A("\t\t\t}")
            A("\t\t}")
            A("\t}")
            # mesh model
            mp = mesh.position
            ms = mesh.scale
            A("\tModel: %d, \"Model::%s\", \"Mesh\" {" % (meshid, _sanitize_name(m_name)))
            A("\t\tVersion: 232")
            A("\t\tProperties70:  {")
            A("\t\t\tP: \"InheritType\", \"enum\", \"\", \"\",1")
            A("\t\t\tP: \"ScalingMax\", \"Vector3D\", \"Vector\", \"\",0,0,0")
            A("\t\t\tP: \"DefaultAttributeIndex\", \"int\", \"Integer\", \"\",0")
            A("\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",%s,%s,%s" % (_fmt(mp[0]), _fmt(mp[1]), _fmt(mp[2])))
            A("\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",%s,%s,%s" % (_fmt(ms[0]), _fmt(ms[1]), _fmt(ms[2])))
            A("\t\t\tP: \"MaxHandle\", \"int\", \"Integer\", \"UH\",%d" % (mi + 2 + n_nodes))
            A("\t\t}")
            A("\t\tShading: T")
            A("\t\tCulling: \"CullingOff\"")
            A("\t}")
            mi += 1

    # --- materials + textures ---
    for i, mm in enumerate(model.materials):
        A("\tMaterial: %d, \"Material::%s\", \"\" {" % (40000 + i, _sanitize_name(mm.name)))
        A("\t\tVersion: 102")
        A("\t\tShadingModel: \"phong\"")
        A("\t\tMultiLayer: 0")
        A("\t\tProperties70:  {")
        A("\t\t}")
        A("\t}")
        df = getattr(mm, "diffuse_file", None)
        if df:
            conns.append("\tC: \"OP\",%d,%d, \"DiffuseColor\"" % (50000 + model.tex_ids[mm.diffuse], 40000 + i))
            conns.append("\tC: \"OO\",%d,%d" % (60000 + model.tex_ids[mm.diffuse], 50000 + model.tex_ids[mm.diffuse]))
    for name_, fname in model.tex_list:
        if not fname:
            continue
        rel = os.path.relpath(fname, out_dir)
        nid = model.tex_ids[name_]
        A("\tTexture: %d, \"Texture::%s\", \"\" {" % (50000 + nid, _sanitize_name(name_)))
        A("\t\tType: \"TextureVideoClip\"")
        A("\t\tVersion: 202")
        A("\t\tTextureName: \"Texture::%s\"" % _sanitize_name(name_))
        A("\t\tProperties70:  {")
        A("\t\t\tP: \"UVSet\", \"KString\", \"\", \"\", \"UVChannel_1\"")
        A("\t\t\tP: \"UseMaterial\", \"bool\", \"\", \"\",1")
        A("\t\t}")
        A("\t\tMedia: \"Video::%s\"" % _sanitize_name(name_))
        A("\t\tFileName: \"%s\"" % fname)
        A("\t\tRelativeFilename: \"%s\"" % rel)
        A("\t}")
        A("\tVideo: %d, \"Video::%s\", \"Clip\" {" % (60000 + nid, _sanitize_name(name_)))
        A("\t\tType: \"Clip\"")
        A("\t\tProperties70:  {")
        A("\t\t\tP: \"Path\", \"KString\", \"XRefUrl\", \"\", \"%s\"" % fname)
        A("\t\t}")
        A("\t\tFileName: \"%s\"" % fname)
        A("\t\tRelativeFilename: \"%s\"" % rel)
        A("\t}")
    A("}")
    A("")
    A("Connections:  {")
    A("\tC: \"OO\",0,0")
    for c in conns:
        A(c)
    A("}")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    log("  wrote %s" % path)


# ---------------------------------------------------------------------------
# texture export
# ---------------------------------------------------------------------------

def export_textures(model, out_dir, log=print, skip=False):
    """Decode every referenced texture into out_dir/textures/*.png."""
    if skip:
        return
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    written = {}
    for name_, fname in model.tex_list:
        if not fname:
            log("  ! texture not found: %s" % name_)
            continue
        surf = decode_texture_file(fname, log)
        if surf is None:
            continue
        out_path = os.path.join(tex_dir, os.path.splitext(os.path.basename(name_))[0] + ".png")
        try:
            write_png(out_path, surf.width, surf.height, surf.rgba)
            written[name_] = out_path
            log("  texture %s -> %s (%dx%d)" % (os.path.basename(fname), out_path, surf.width, surf.height))
        except Exception as e:
            log("  ! failed writing %s: %s" % (out_path, e))
    return written


# ---------------------------------------------------------------------------
# CLI / drag & drop
# ---------------------------------------------------------------------------

def process_one(pig_path, args, log=print):
    base = os.path.basename(pig_path)
    stem = os.path.splitext(base)[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(pig_path)), stem + "_out")
    os.makedirs(out_dir, exist_ok=True)

    log("== %s ==" % base)
    model = parse_pig(pig_path, log)
    if model is None:
        log("! failed to parse %s" % base)
        return False

    if args.info:
        return True

    written = export_textures(model, out_dir, log, skip=args.skip_textures)
    if written:
        # refresh material file pointers to the exported PNGs so MTL/FBX
        # reference the local copies
        for mm in model.materials:
            if getattr(mm, "diffuse_file", None):
                key = mm.diffuse
                if key in written:
                    mm.diffuse_file = written[key]
            if getattr(mm, "normal_file", None):
                key = mm.normal
                if key in written:
                    mm.normal_file = written[key]

    ok = True
    if not args.no_obj:
        export_obj(model, stem, out_dir, log)
    if not args.no_fbx:
        export_fbx(model, stem, out_dir, log)
    log("done: %s" % out_dir)
    return ok


class Args:
    pass


def main(argv):
    args = Args()
    args.info = False
    args.no_obj = False
    args.no_fbx = False
    args.skip_textures = False
    quiet = False
    targets = []
    for a in argv[1:]:
        if a == "--info":
            args.info = True
        elif a == "--no-obj":
            args.no_obj = True
        elif a == "--no-fbx":
            args.no_fbx = True
        elif a == "--skip-textures":
            args.skip_textures = True
        elif a in ("-q", "--quiet"):
            quiet = True
        else:
            targets.append(a)

    def log(msg=""):
        if not quiet:
            print(msg)

    if not targets:
        print("PIG2OBJ - Gameloft .pig -> OBJ/FBX converter")
        print("usage: python pig2obj.py file.pig [more.pig] [folder] [options]")
        print("   (drag & drop .pig files onto pig2obj.py)")
        print("options: --info --no-obj --no-fbx --skip-textures -q")
        return 1

    files = []
    for t in targets:
        if os.path.isdir(t):
            for root, _, fnames in os.walk(t):
                if "_out" in root:
                    continue
                for fn in fnames:
                    if fn.lower().endswith(".pig"):
                        files.append(os.path.join(root, fn))
        elif os.path.isfile(t):
            files.append(t)
        else:
            print("! not found: %s" % t)

    if not files:
        print("! no .pig files given")
        return 1

    ok = True
    for p in files:
        try:
            if not process_one(p, args, log):
                ok = False
        except Exception as e:
            import traceback
            print("! error converting %s: %s" % (p, e))
            if not quiet:
                traceback.print_exc()
            ok = False

    print("\nDone. %d file(s) processed." % len(files))
    if sys.platform == "win32" and not args.info:
        try:
            input("Press Enter to close...")
        except EOFError:
            pass
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
