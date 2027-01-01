#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "pillow>=10.1"]
# ///
"""古法截屏：把截图变成拿手机拍电脑屏幕的照片。"""
import argparse
import ctypes
import glob
import io
import json
import math
import os
import plistlib
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageGrab, ImageOps

VERSION = "2.1"
F32 = np.float32
RATE = 44100
MATRIX = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
# degrees, how much of the frame the screen fills, hand shake in pixels
STYLES = {
    "稳拍": dict(roll=1.1, yaw=6.5, pitch=3, fill=.97, shake=.5),
    "手抖": dict(roll=4, yaw=6, pitch=5, fill=.97, shake=42),
    "凑近": dict(roll=2.5, yaw=7, pitch=5, fill=2.6, shake=.8),
    "横着拍": dict(roll=1.5, yaw=6, pitch=4, fill=.97, shake=.6, quarter=90),
    "闪光灯": dict(roll=1.5, yaw=4, pitch=3, fill=1.12, shake=.5, flash=1, gain=.85),
    "过曝": dict(roll=2, yaw=6, pitch=3, fill=.97, shake=.6, gain=11, veil=.42),
    "太暗": dict(roll=1.5, yaw=6, pitch=3, fill=.97, shake=.8, gain=.09, grain=5),
    "串色": dict(roll=1.5, yaw=6, pitch=3, fill=.97, shake=.5, gain=1.5, swap=1),
    "举高": dict(roll=2, yaw=4, pitch=3, fill=.62, shake=.6, high=-52, up=11, computer=1),
    "站远": dict(roll=1.2, yaw=5, pitch=3, fill=.40, shake=.6, up=14, computer=1),
    "红点镜": dict(roll=1.2, yaw=5, pitch=3, fill=.90, shake=.6, computer=1, sight=1),
    "瞄准镜": dict(roll=1.2, yaw=5, pitch=3, fill=.90, shake=.6, computer=1, sight=1),
    "指屏幕": dict(roll=1.5, yaw=6, pitch=3, fill=.97, shake=.6, finger=1),
    "相机界面": dict(roll=1.5, yaw=6, pitch=3, fill=.97, shake=.6, app=1),
    "水碗": dict(flat=1),
    "手抄": dict(flat=1),
}


def linear(a):
    a = np.asarray(a, F32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4).astype(F32)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def look(tex, u, v):
    """Bilinear lookup, clamped to the edge."""
    h, w = tex.shape[:2]
    u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
    i, j = np.minimum(u.astype(np.int32), w - 2), np.minimum(v.astype(np.int32), h - 2)
    a, b = (u - i).astype(F32)[..., None], (v - j).astype(F32)[..., None]
    t, k = tex.reshape(h * w, -1), j.astype(np.intp) * w + i                  # one index and take: three times as fast as tex[j, i]
    p, q, r, s = (t.take(k + o, 0) for o in (0, 1, w, w + 1))
    q -= p
    q *= a
    p += q
    s -= r
    s *= a
    r += s
    r -= p
    r *= b
    r += p
    return r


# ---- things in the room, in centimetres ----

KEYS = [["esc"] + ["F%d" % i for i in range(1, 13)] + [""], list("`1234567890-=") + ["delete"], ["tab"] + list("QWERTYUIOP[]\\"), ["caps"] + list("ASDFGHJKL;'") + ["return"],
        ["shift"] + list("ZXCVBNM,./") + ["shift"], ["fn", "ctrl", "opt", "cmd", " ", "cmd", "opt", "<", "^", ">"]]
WIDE = [[1] * 14, [1] * 13 + [1.5], [1.5] + [1] * 13, [1.8] + [1] * 11 + [1.7], [2.3] + [1] * 10 + [2.2], [1, 1, 1, 1.25, 5, 1.25, 1, 1, 1, 1]]


def blur(im, s):
    """Gaussian blur of a float picture; wide ones are done on a smaller copy."""
    f = max(1, int(s / 2))
    h, w = im.shape[:2]
    a = im.reshape(h, w, -1)
    if f > 1:
        size = (max(2, w // f), max(2, h // f))
        a = scaled(a, *size, Image.BOX)
    r = max(1, math.ceil(2.6 * s / f))
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * max(s / f, .05) ** 2)).astype(F32)
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(3)], mode="edge")
        n = a.shape[ax]
        a = sum((p[i:i + n] if ax == 0 else p[:, i:i + n]) * v for i, v in enumerate(g / g.sum()))
    if f > 1:
        a = scaled(a, w, h, Image.BILINEAR)
    return a.reshape(im.shape)


font = lru_cache(None)(ImageFont.load_default)


def keyboard(width, depth, top, pitch, lap, metal, cap, ink, k=62):
    """A keyboard seen from above, as a picture with k pixels to the centimetre."""
    size, x0 = (int(width * k), int(depth * k)), (width - 14.5 * pitch) / 2
    dim = lambda c, f: tuple(min(255, int(v * f)) for v in c)
    im, gap = Image.new("RGB", size, metal), .26
    caps, y = [], top
    for names, widths in zip(KEYS, WIDE):
        x, h = x0, pitch * (.55 if names[0] == "esc" else 1)
        for n, w in zip(names, widths):
            caps.append((n, h, [x * k, y * k, (x + w * pitch - gap) * k, (y + h - gap) * k]))
            x += w * pitch
        y += h
    dark = Image.new("L", size)                         # the shade the keys cast on what is under them
    for _, _, b in caps:
        ImageDraw.Draw(dark).rounded_rectangle([b[0] - .03 * k, b[1], b[2] + .03 * k, b[3] + .10 * k], .2 * k, 255)
    im.paste(dim(metal, .22), mask=dark.filter(ImageFilter.GaussianBlur(.055 * k)))
    d = ImageDraw.Draw(im)
    for n, h, b in caps:
        d.rounded_rectangle([b[0], b[1] + .02 * k, b[2], b[3] + .075 * k], .19 * k, dim(cap, .5))      # the front wall of the key
        d.rounded_rectangle(b, .17 * k, dim(cap, 1.7))                                               # its far edge catches the screen
        d.rounded_rectangle([b[0] + 1, b[1] + 2.4, b[2] - 1, b[3]], .16 * k, cap)
        mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not n and lap:                               # fingerprint key
            r = .36 * k
            d.ellipse([mx - r, my - r, mx + r, my + r], outline=dim(cap, 2.2), width=2)
        elif len(n) == 1:
            up = dict(zip("`1234567890-=[]\\;',./", "~!@#$%^&*()_+{}|:\"<>?")).get(n)
            f = font(int((.40 if not up else .30) * k))
            d.text((mx, my + (.24 * k if up else 0)), n, ink, font=f, anchor="mm")
            if up:
                d.text((mx, my - .26 * k), up, ink, font=f, anchor="mm")
        else:
            small = font(int(.22 * k))
            d.text((mx, b[3] - .10 * k) if h < pitch else (b[0] + .15 * k, b[3] - .16 * k), n, ink, font=small, anchor="ms" if h < pitch else "ls")
    if lap:
        d.rounded_rectangle([(width / 2 - 6.4) * k, (y + .7) * k, (width / 2 + 6.4) * k, (depth - .5) * k], .5 * k, fill=dim(metal, .98), outline=dim(metal, .66), width=2)
    pic, rng = linear(im), np.random.default_rng(4)     # always the same keyboard
    for n, h, b in caps:
        x0, y0, x1, y1 = (int(v) for v in b)
        x1, y1 = min(x1, size[0]), min(y1, size[1])
        y, x = np.mgrid[0:max(0, y1 - y0), 0:max(0, x1 - x0)].astype(F32)
        if x.size:
            x, y = x / k - rng.uniform(.4, .6) * (x1 - x0) / k, y / k - rng.uniform(.4, .6) * h
            dish = 1 + rng.uniform(-.10, .10) + .22 * y / h + rng.uniform(-.06, .06) * x
            used = rng.uniform(.3, 1) * (1 if n in tuple(" EASDTNIOL") + ("return", "delete", "cmd") else .25)
            shine = used * np.exp(-(x / rng.uniform(.38, .6)) ** 2 - (y / rng.uniform(.34, .5)) ** 2)      # rubbed smooth by fingers
            pic[y0:y1, x0:x1] = pic[y0:y1, x0:x1] * dish[..., None] + (.022 * shine)[..., None]
    dust = rng.random(pic.shape[:2], F32) > .9993
    pic += (blur(dust.astype(F32), 1.1) * .5)[..., None]
    return pic.astype(F32), k


def noise(rng, h, w, k):
    return np.asarray(Image.fromarray(rng.normal(0, 1, (h // k + 2, w // k + 2)).astype(F32)).resize((w, h), Image.BICUBIC))


def wood(rng, k=14, w=150, h=80):
    W, H = w * k, h * k
    fine = np.asarray(Image.fromarray(rng.normal(0, 1, (H // 2, W // 90)).astype(F32)).resize((W, H), Image.BICUBIC))
    broad = np.asarray(Image.fromarray(rng.normal(0, 1, (H // 40, W // 260 + 2)).astype(F32)).resize((W, H), Image.BICUBIC))
    tone = np.array([[.40, .27, .165], [.52, .43, .33], [.23, .145, .09], [.62, .61, .59]][rng.integers(4)], F32)
    grain = 1 + (.05 * fine + .08 * broad) * (.25 if tone[2] > .5 else 1)       # the last one is a white desk
    return (tone * grain[..., None]).astype(F32), k


def paint(rng, k=8, w=320, h=130):
    return (1 + .018 * noise(rng, h * k, w * k, 90) + .010 * noise(rng, h * k, w * k, 9) + .008 * noise(rng, h * k, w * k, 2)), k


def smooth(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def box(x, y, hx, hy, r):
    """Signed distance to a rounded rectangle."""
    q, p = np.abs(x) - hx + r, np.abs(y) - hy + r
    return np.hypot(np.maximum(q, 0), np.maximum(p, 0)) + np.minimum(np.maximum(q, p), 0) - r


class Device:
    """The screen is the plane z = 0, x to the right, y down, z towards the viewer."""

    def __init__(self, kind, aspect, rng, bare=False):
        self.lap, self.bare = kind == "笔记本", bare
        self.w = 30.4 if self.lap else 53.
        self.h = self.w / aspect
        if bare:                                        # nothing of the rest will show
            return
        self.desk, self.dk = wood(rng)
        self.wall, self.wk = paint(rng)
        self.tint = np.array([[.50, .47, .42], [.46, .47, .47], [.41, .46, .48], [.56, .55, .52]][rng.integers(4)], F32)
        self.metal = np.array([[.44, .445, .46], [.44, .445, .46], [.12, .125, .135]][rng.integers(3)], F32)
        s = float(rng.choice([-1, 1]))                  # plain floats: a numpy one would turn whole pictures into float64
        self.sun = (rng.uniform(-60, 60), rng.uniform(.5, 1.1) * s, rng.uniform(.10, .45))
        self.mug = (-s * (self.w / 2 + rng.uniform(6, 13)), rng.uniform(-24, -12), np.array([[.62, .60, .56], [.10, .16, .24], [.42, .10, .07], [.05, .05, .055]][rng.integers(4)], F32))
        self.books = (s * (self.w / 2 + rng.uniform(10, 20)), rng.uniform(-34, -24), (rng.uniform(.05, .42, (4, 1)) * rng.uniform(.55, 1.2, (4, 3))).astype(F32), rng.uniform(-2, 2, 4).tolist(), rng.uniform(1.4, 3.2, 4).cumsum().tolist())
        self.socket = (s * rng.uniform(.75, 1.25) * self.w, rng.uniform(16, 34))
        self.cable = rng.uniform(-5, 5, 4).tolist()
        if self.lap:
            self.side, self.top, self.chin, self.round, self.thick, a = .50, .80, 1.25, .95, .42, math.radians(rng.uniform(106, 118))
            self.u = np.array([0, -math.cos(a), math.sin(a)])       # along the keyboard, towards the viewer
            self.keys, self.kk = keyboard(self.w + 2 * self.side, 21.5, 1.75, 1.88, True, tuple(int(v * 255) for v in srgb(self.metal)), (30, 30, 33), (200, 200, 200))
        else:
            self.side, self.top, self.chin, self.round, self.thick = .85, .85, 2.0, .30, 1.7
            self.u = np.array([0, 0, 1.])
            self.keys, self.kk = keyboard(29.5, 11.6, .9, 1.9, False, (30, 30, 32), (52, 52, 56), (185, 185, 185))
        self.n = np.array([0, self.u[2], -self.u[1]])                # down, out of the desk
        self.foot = self.h / 2 + self.chin
        self.drop = .9 if self.lap else 11.

    def rect(self, x, y):
        """Signed distance to the outline of the screen housing."""
        return box(x, y - (self.chin - self.top) / 2, self.w / 2 + self.side, (self.h + self.top + self.chin) / 2, self.round)

    def close(self, C, d):
        """Which rays can hit the housing at all."""
        dz = np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2])
        t = -C[2] / dz
        return self.rect(C[0] + t * d[..., 0], C[1] + t * d[..., 1]) < np.hypot(d[..., 0], d[..., 1]) / np.abs(dz) * self.thick + .01

    def room(self, C, d, room, glow):
        """Everything but the screen and its housing, and how far away it is. Near things first: what they hide is not worked out."""
        n, u = self.n.astype(F32), self.u.astype(F32)
        dn, du = d @ n, d @ u
        dn, du = np.where(np.abs(dn) < 1e-6, F32(1e-6), dn), np.where(np.abs(du) < 1e-6, F32(1e-6), du)
        Cn, Cu, base = float(C @ n), float(C @ u), self.foot * float(n[1])
        lap, out, far = self.lap, np.zeros(d.shape, F32), np.full(len(d), 1e8, F32)

        def level(drop):        # where the ray meets a level surface that far below the hinge
            t = (base + drop - Cn) / dn
            return np.where(t > 0, t, F32(1e9)), C[0] + t * d[:, 0], Cu - self.foot * float(u[1]) + t * du

        def upright(s):         # and an upright one that far behind it: x, height above the desk
            t = (s + self.foot * float(u[1]) - Cu) / du
            return np.where(t > 0, t, F32(1e9)), C[0] + t * d[:, 0], base + self.drop - Cn - t * dn

        def put(where, t, colour, *at):
            """colour is worked out from at only where there is nothing nearer yet."""
            k = np.flatnonzero(where & (t < far))
            if k.size:
                out[k], far[k] = colour(*(v[k] for v in at)), t[k]
        if not lap:
            for drop, c in ((self.drop - 1.5, 1), (self.drop - .3, .4)):
                t, x, s = level(drop)
                put(box(x + 3, s - 18.8, 14.75, 5.8, .7) < 0, t, lambda x, s: look(self.keys, (x + 17.75) * self.kk, (s - 13) * self.kk) * (room + glow * (.20 * np.exp(-np.maximum(s, 0) / 20))[..., None]) * c, x, s)
            for drop, c in ((self.drop - .6, 1), (self.drop - .15, .35)):          # base: its top, then its edge
                t, x, s = level(drop)
                e = box(x, s + 3.5, 12, 10.5, 2)
                put(e < 0, t, lambda x, s, e: np.array([.060, .060, .064], F32) * room * (c * (1 - .72 * np.exp(-np.maximum(box(x, s + 6, 3.4, .8, .3), 0) / 1.6)) * (1 - .35 * smooth(-s, 0, 8)) * (1 + 1.6 * smooth(e, -.22, -.05)))[..., None] + glow * .010 * c, x, s, e)
            t, x, y = upright(-6)                       # neck, in the shade of the panel
            put((np.abs(x) < 3.3) & (y > 0) & (y < 30), t, lambda x, y: np.array([.055, .055, .058], F32) * room * ((.20 + .8 * smooth(self.drop - y, .5, 7)) * (1.1 - .35 * np.abs(x / 3.3) ** 3))[..., None] * (1 - .5 * np.exp(-np.maximum(y - .6, 0) / .5))[..., None], x, y)
            t, x, y = upright(-9)
            way = self.cable[0] + 3 * np.sin(y / 5 + self.cable[1])
            put((np.abs(x - way) < .3) & (y > 0) & (y < 24), t, lambda: np.array([.012, .012, .013], F32) * room)
        else:
            t, x, s = level(-.12)                       # hinge
            put((np.abs(x) < self.w * .39) & (np.abs(s - .1) < .42), t, lambda s: np.array([.010, .010, .011], F32) * room * (1 + 1.4 * np.exp(-((s - .28) / .10) ** 2))[..., None], s)

            def deck(x, s, e):
                s = np.clip(s, -1, 60)
                lit = room * (1 - .80 * np.exp(-np.maximum(s, 0) / .7))[..., None] + glow * (.70 * np.exp(-np.maximum(s, 0) / 8) * smooth(s, .2, 2.2) * (1 - .5 * smooth(np.abs(x), self.w * .3, self.w * .55)))[..., None]
                return look(self.keys, (x + self.w / 2 + self.side) * self.kk, np.maximum(s, 0) * self.kk) * lit * c * (1 + .5 * smooth(e, -.12, -.03))[..., None]
            for drop, c in ((0, 1), (.75, .30)):
                t, x, s = level(drop)
                e = box(x, s - 10.65, self.w / 2 + self.side, 10.85, .95)
                put(e < 0, t, deck, x, s, e)
        # a mug, some books, cables
        cx, cs, tone = self.mug
        t, x, y = upright(cs)

        def mug(x, y):
            q = np.clip((x - cx) / 4.1, -1, 1)
            return tone * room * (.35 + .75 * np.clip(1 - (q + .35 * np.sign(self.sun[1])) ** 2, 0, 1) + .9 * np.exp(-((q + .5) / .07) ** 2) * smooth(y, 1, 3))[..., None] * (1 - .5 * np.exp(-np.maximum(y, 0) / .6))[..., None]
        ring = np.abs(np.hypot((x - cx - 4.6), (y - 5) * .8) - 2.1) < .55
        put(((np.abs(x - cx) < 4.1) & (y > 0) & (y < 9.6 + .5 * (1 - ((x - cx) / 4.1) ** 2))) | (ring & (x > cx + 4)), t, mug, x, y)
        cx, cs, tones, slip, tops = self.books
        t, x, y = upright(cs)
        for i in range(4):
            low = tops[i - 1] if i else 0
            f = (y - low) / (tops[i] - low)
            put((np.abs(x - cx - slip[i]) < 11.5) & (f > 0) & (f < 1), t, lambda f: tones[i] * room * (.35 + .5 * np.clip(f * (1 - f) * 5, 0, 1))[..., None], f)

        def desk(x, s, dn, d):                          # with what stands on it leaving a shade
            if lap:
                shade = .70 * np.exp(-np.maximum(box(x, s - 10.7, self.w / 2 + self.side, 10.8, 1), 0) / 1.0)
            else:
                shade = .72 * np.exp(-np.maximum(box(x, s + 3.5, 12, 10.5, 2), 0) / .9) + .30 * np.exp(-np.maximum(box(x, s + 2, self.w / 2, 7, 3), 0) / 9)
                shade = np.maximum(shade, .6 * np.exp(-np.maximum(box(x + 3, s - 18.8, 14.75, 5.8, .8), 0) / .7))
            for ox, os, r in ((self.mug[0], self.mug[1], 4.2), (self.books[0], self.books[1], 11)):
                shade = np.maximum(shade, .62 * np.exp(-np.maximum(np.hypot(x - ox, (s - os) * (1 if r < 5 else 2)) - r, 0) / 1.6))
            lit = room * (1 - np.minimum(shade, .92))[..., None] + glow * (.24 * np.exp(-np.hypot(np.maximum(s, 0), np.maximum(np.abs(x) - self.w / 3, 0)) / 15))[..., None]
            fresnel = .05 + .5 * np.clip(1 - np.abs(dn) / np.sqrt(dot(d, d)), 0, 1) ** 4
            return look(self.desk, (x + 75) * self.dk, (s + 62) * self.dk) * lit + (self.tint * room * .5 * fresnel[..., None])
        t, x, s = level(self.drop)
        put((s > -62) & (t < 1e8), t, desk, x, s, dn, d)

        def wall(x, y):
            light = .62 + .30 * np.clip(y / 80, 0, 1) + self.sun[2] * smooth(x * self.sun[1] + y * .8 + self.sun[0], -18, 18)
            halo = np.exp(-((x / (self.w * .9)) ** 2 + ((y - self.h * .6 - self.drop) / (self.h * 1.0)) ** 2))
            wall = self.tint * (room * light[..., None] * look(self.wall[..., None], np.abs((x + 480) % 640 - 320) * self.wk, np.abs((y + 150) % 260 - 130) * self.wk) + glow * .05 * halo[..., None])
            sx, sy = x - self.socket[0], y - self.socket[1]
            plate = box(sx, sy, 4.3, 4.3, .5)
            wall *= (1 - .35 * np.exp(-np.maximum(plate, 0) / .5))[..., None]
            k = np.flatnonzero(plate < 0)
            if k.size:
                sx, sy = sx[k], sy[k]
                holes = np.minimum(box(sx - 1, sy - 1.3, .3, .75, .1), np.minimum(box(sx + 1, sy - 1.3, .3, .75, .1), box(sx, sy + 1.6, .25, .7, .1)))
                wall[k] = np.array([.70, .69, .66], F32) * room * light[k, None] * np.where(holes < 0, F32(.12), F32(1))[..., None]
            return wall
        t, x, y = upright(-62)
        put(t < 1e8, t, wall, x, y)
        return out, far

    def housing(self, C, d, room, glow, mirror):
        """The frame round the screen: colour and whether the ray hits it."""
        dz = np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2])
        t = -C[2] / dz
        X, Y = C[0] + t * d[..., 0], C[1] + t * d[..., 1]
        e, hit = self.rect(X, Y), np.zeros(d.shape[:-1], bool)
        out = np.zeros(d.shape, F32)
        shell = self.metal if self.lap else np.array([.040, .040, .043], F32)
        for z in np.linspace(self.thick, 0, 7)[:-1]:        # the edge of the panel, seen at an angle
            q = (-z - C[2]) / dz
            x, y = C[0] + q * d[..., 0], C[1] + q * d[..., 1]
            f = self.rect(x, y)
            up = np.clip(-y / self.h, -.5, .5)
            out = np.where((f < 0)[..., None], shell * room * (.42 + .5 * up + .35 * (1 - z / self.thick))[..., None], out)
            hit |= f < 0
        glass = np.array([.0045, .0045, .005], F32) * room + mirror
        near = np.maximum(np.abs(X) - self.w / 2, np.abs(Y) - self.h / 2)          # distance from the lit part
        glass = glass + glow * (.010 * np.exp(-np.maximum(near, 0) / .25))[..., None]
        if self.lap:
            r = np.hypot(X, Y + self.h / 2 + self.top / 2)
            glass = np.where((r < .17)[..., None], np.array([.010, .012, .020], F32) * room + mirror * .4, glass)
            glass = np.where((np.hypot(X + .05, Y + self.h / 2 + self.top / 2 + .05) < .045)[..., None], np.array([.16, .19, .26], F32) * room, glass)
            glass = np.where((np.hypot(X - .75, Y + self.h / 2 + self.top / 2) < .06)[..., None], np.array([.002, .002, .002], F32), glass)
            rim = [(-.05, shell * room * (.75 + .9 * np.clip(.5 - Y / self.h + .5 * X / self.w * self.sun[1], 0, 1))[..., None]), (-.13, np.array([.004, .004, .004], F32) * room)]
        else:
            plastic = np.array([.034, .034, .036], F32) * room * (1 + .12 * np.clip(-Y / self.h, -.5, .5))[..., None] + mirror * .35 + glow * (.012 * np.exp(-np.maximum(near, 0) / .35))[..., None]
            glass = np.where((near > .28)[..., None], plastic, glass * .8)
            glass = np.where((np.abs(near - .28) < .035)[..., None], plastic * .15, glass)
            led = np.hypot(np.maximum(np.abs(X - self.w / 2 + 1.6) - .2, 0), Y - self.h / 2 - 1.2)
            glass = glass + np.array([.45, .75, 1.], F32) * (.9 * smooth(-led, -.09, -.03) + .05 * np.exp(-led / .18))[..., None]
            rim = [(-.05, shell * room * (.9 + 2 * np.clip(.5 - Y / self.h, 0, 1))[..., None])]
        for lim, c in reversed(rim):
            glass = np.where((e > lim)[..., None], c, glass)
        return np.where((e < 0)[..., None], glass, out), hit | (e < 0)


# ---- the viewer, seen in the glass ----

V = lambda *a: np.array(a, F32)
unit = lambda a: a / np.sqrt((a * a).sum(-1, keepdims=True))
size_ = lambda a: np.sqrt(np.einsum("ij,ij->i", a, a))


def roll_(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def melt(a, b, k):
    """The nearer of two surfaces, with the crease between them filled in."""
    h = np.maximum(k - np.abs(a - b), 0)
    return np.minimum(a, b) - h * h / (4 * k)


class Part:
    """Rods, eggs and slabs melted into one body of one stuff, in a frame of its own. Distances in centimetres.
    Those with the same k are melted together, in one go, then the groups with each other; what is cut away comes last."""

    def __init__(self, stuff, turned=None, at=(0, 0, 0), rough=None):
        self.stuff, self.R, self.o, self.rough = stuff, np.eye(3, dtype=F32) if turned is None else turned.astype(F32), V(*at), rough
        self.rods, self.eggs, self.slabs, self.cuts, self.balls = {}, {}, [], [], []

    def rod(self, a, b, ra, rb=None, k=.3):
        a, b, rb = V(*a), V(*b), ra if rb is None else rb
        self.rods.setdefault(k, []).append((a, b - a, ra, rb - ra))
        self.balls.append(((a + b) / 2, float(np.linalg.norm(b - a)) / 2 + max(ra, rb)))
        return self

    def egg(self, c, r, k=.3, cut=False, turned=None):
        c, r = V(*c), V(*r)
        m = (np.eye(3, dtype=F32) if turned is None else turned.astype(F32)) / r        # to a ball of radius 1
        (self.cuts if cut else self.eggs.setdefault(k, [])).append((m, c @ m, r) + ((k,) if cut else ()))
        if not cut:
            self.balls.append((c, float(r.max())))
        return self

    def slab(self, c, h, r):
        self.slabs.append((V(*c), V(*h), r))
        self.balls.append((V(*c), float(np.linalg.norm(h))))
        return self

    def done(self):
        mid = sum(c for c, _ in self.balls) / len(self.balls)
        self.reach = max(float(np.linalg.norm(c - mid)) + r for c, r in self.balls) + .6
        self.centre = self.R @ mid + self.o
        self.groups = []
        for k in sorted({**self.rods, **self.eggs}):
            rods = [np.array(v, F32) for v in zip(*self.rods.get(k, []))]
            eggs = [np.concatenate(v, i) for i, v in zip((1, 0, 0), zip(*self.eggs.get(k, [])))]
            self.groups.append((k, rods, eggs))
        return self

    def inside(self, p):
        return (p - self.o) @ self.R

    @staticmethod
    def egg_far(q, m, c, r):
        v = (q @ m - c).reshape(len(q), -1, 3)
        e, v = np.sqrt(np.einsum("ijk,ijk->ij", v, v)), v / r.reshape(-1, 3)
        return e * (e - 1) / np.maximum(np.sqrt(np.einsum("ijk,ijk->ij", v, v)), 1e-4)

    def __call__(self, p):
        q, d = self.inside(p), None
        for k, rods, eggs in self.groups:
            all_ = []
            if rods:
                a, b, ra, rb = rods
                bb, along = (b * b).sum(1), q @ b.T - (a * b).sum(1)
                t = np.clip(along / bb, 0, 1)
                far = (q * q).sum(1)[:, None] - 2 * (q @ a.T) + (a * a).sum(1) + t * (t * bb - 2 * along)
                all_.append(np.sqrt(np.maximum(far, 1e-6)) - ra - rb * t)
            if eggs:
                all_.append(self.egg_far(q, *eggs))
            e = np.concatenate(all_, 1) if len(all_) > 1 else all_[0]
            low = e.min(1)
            if e.shape[1] > 1:
                low = low - F32(k / 2.8) * np.log(np.exp((low[:, None] - e) * F32(2.8 / k)).sum(1))
            d = low if d is None else melt(d, low, k)
        for c, h, r in self.slabs:
            v = np.abs(q - c) - h + r
            e = size_(np.maximum(v, 0)) + np.minimum(v.max(1), 0) - r
            d = e if d is None else np.minimum(d, e)
        for m, c, r, k in self.cuts:
            d = -melt(-d, self.egg_far(q, m, c, r)[:, 0], k)
        return d if self.rough is None else d + self.rough(q)


def nearest(parts, p, which=False):
    """Distance to the nearest part; parts that are too far off to matter for this lot of points are skipped."""
    mid = p.mean(0)
    wide = float(size_(p - mid).max())
    d, who = np.full(len(p), 1e3, F32), np.zeros(len(p), np.int8)
    for low, i in sorted((float(np.linalg.norm(part.centre - mid)) - part.reach - wide, i) for i, part in enumerate(parts)):
        if low > d.max():
            break
        e = parts[i](p)
        if which:
            who[e < d] = i
        d = np.minimum(d, e)
    return (d, who) if which else d


def hand(part, at, f, n, side, flex, fan, r, anchor=None, thumb=None):
    """A hand: f is where the fingers point, n is out of its back; flex holds the bend of the three joints of each finger.
    anchor puts the middle joint of the middle finger there instead of the palm. Returns the wrist."""
    f = unit(V(*f))
    n = unit(V(*n) - f * float(V(*n) @ f))
    s, o = np.cross(f, n) * side, V(*at)
    bones, scale = [], r
    for i, (across, along, lens, thick) in enumerate(((-2.75, 4.1, (3.9, 2.4, 1.6), .80), (-.95, 4.5, (4.3, 2.8, 1.7), .82), (.85, 4.2, (4., 2.6, 1.7), .77), (2.5, 3.5, (3.1, 1.9, 1.5), .67))):
        turnby, bend, p = fan * (i - 1.3), 0., (across * s + along * f)
        g = f * math.cos(turnby) + s * math.sin(turnby)
        joints = [p]
        for length, a in zip(lens, flex[i]):
            bend += math.radians(a)
            joints.append(joints[-1] + length * (g * math.cos(bend) - n * math.sin(bend)))
        bones.append(([scale * j for j in joints], across, thick * scale))
    if anchor is not None:
        o = V(*anchor) - bones[1][0][1]
    wrist = o - 5.2 * scale * f
    part.rod(wrist - f * scale, o - 1.5 * scale * f, 2.35 * scale, 2.5 * scale)
    for joints, across, t in bones:
        part.rod(o + scale * (-2.8 * f + .62 * across * s - .1 * n), o + joints[0] - .35 * n, 1.35 * scale, t * 1.28, 1.6)
    if thumb is not None:
        a, b, c = o + scale * (-2.6 * f - 2.0 * s - .7 * n), *(V(*q) for q in thumb)
        part.rod(a, b, 1.55 * scale, 1.05 * scale, 1.8).rod(b, c, .98 * scale, .80 * scale, .5)
    for joints, _, t in bones:
        for j, (a, b) in enumerate(zip(joints, joints[1:])):
            part.rod(o + a, o + b, t * (1.12, 1.04, .95)[j], t * (1.02, .93, .80)[j], .28)
    return wrist


def elbow(s, w, a, b, pole):
    """Where the elbow goes, for a shoulder, a wrist and two bones between them."""
    way = w - s
    far = float(np.linalg.norm(way))
    way, far = way / far, min(far, .985 * (a + b))
    t = (a * a - b * b + far * far) / (2 * far)
    pole = V(*pole)
    return s + way * t + unit(pole - way * float(pole @ way)) * math.sqrt(max(a * a - t * t, 0))


class Mirror:
    """A picture of what the dark glass reflects towards the lens, on the plane of the screen.

    The lens sees itself straight in front of it, at the origin of everything here. Anything z cm behind the lens is as far
    behind the glass as in front of it, so it shows up smaller by D / (2D + z)."""

    def __init__(self, dev, C, room, glow, rng, wide, roll, me=None):
        self.C, self.D, self.rng, self.roll, self.dev = C, float(C[2]), rng, roll, dev
        k, self.cell = 12 if dev.lap else 10, 2.
        self.x0, self.y0 = -dev.w / 2 - 3, -dev.h / 2 - 3
        self.size = w, h = int((dev.w + 6) * k), int((dev.h + 6) * k)
        y, x = np.mgrid[0:h, 0:w].astype(F32)
        self.eye = V(0, 0, -2 * self.D)
        self.d = unit(np.stack([(x + .5) / k + self.x0 - C[0], (y + .5) / k + self.y0 - C[1], np.full_like(x, self.D)], 2).astype(F32))
        self.light, self.glow = room, glow
        back = self.room()
        if me is None:
            self.person(wide)
            front, cover, z = self.render()
        else:
            front, cover, z, back = self.photo(me, back)
        s = (.06, .09) if dev.lap else (.14, .18)                           # a laptop is glossy, a monitor is matt; what is further off is less sharp
        both = blur(np.concatenate([front * cover[..., None], cover[..., None]], 2), s[0] * k)
        back = .94 * blur(back, s[1] * k) + .06 * blur(back, 1.1 * k)
        im = back * (1 - both[..., 3:]) + both[..., :3]
        # how far each point goes along with the lens: what is held, all the way; the rest, by its distance
        held = Image.fromarray(((cover > 0) & (z < 9)).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))
        held = blur(np.asarray(held, F32) / 255, .15 * k)
        self.along = (held + (1 - held) * blur(1 - self.D / (2 * self.D + z), .5 * k))[..., None]
        shift = max(1, round(.09 * k))
        im = .8 * im + .2 * np.roll(im, (shift, shift // 2), (0, 1))            # front and back of the glass
        im = im * (.060 if dev.lap else .042) + (0 if dev.lap else .010) * room
        self.K = 2 * k
        self.im = scaled(im.astype(F32), 2 * w, 2 * h)

    # -- behind the viewer --

    def room(self):
        r, room = self.rng, self.light
        a = math.radians(r.uniform(106, 118)) if self.dev.lap else math.pi / 2          # a tilted lid looks up at the ceiling
        self.down, u = getattr(self.dev, "n", V(0, math.sin(a), math.cos(a))), getattr(self.dev, "u", V(0, -math.cos(a), math.sin(a)))
        axes = np.stack([V(1, 0, 0), V(*self.down), V(*u)], 1)
        d, eye = self.d @ axes, self.eye @ axes
        left, right, top, floor, far = -r.uniform(120, 260), r.uniform(120, 260), -r.uniform(135, 165), 110., r.uniform(170, 300)
        put = lambda v: np.where(np.abs(v) < 1e-5, 1e-5, v)
        ts = np.stack([(far - eye[2]) / put(d[..., 2]), (np.where(d[..., 1] < 0, top, floor) - eye[1]) / put(d[..., 1]), (np.where(d[..., 0] < 0, left, right) - eye[0]) / put(d[..., 0])], 2)
        ts = np.where(ts > 0, ts, 1e9)
        face, t = ts.argmin(2), ts.min(2)
        p = eye + t[..., None] * d
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        wall = np.array([[.62, .59, .54], [.60, .61, .61], [.55, .59, .62], [.66, .62, .55]][r.integers(4)], F32)
        lamp = V(r.uniform(-85, 85), top, r.uniform(.25, .85) * far)
        self.lamp_ = V(*(axes @ lamp))
        out = np.where((face == 1)[..., None], np.where((y > 0)[..., None], V(.24, .17, .12), V(.72, .71, .69)), wall)
        side = r.choice([-1, 1])
        back = face == 0

        def patch(where, x0, y0, x1, y1, colour, edge=0., glow=False):
            """A flat thing on the back wall, with a shaded edge."""
            nonlocal out, shine
            e = box(x - (x0 + x1) / 2, y - (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2, .5)
            if edge:
                out = np.where((where & (e > 0))[..., None], out * (1 - .45 * np.exp(-np.maximum(e, 0) / edge))[..., None], out)
            out = np.where((where & (e < 0))[..., None], 0 if glow else colour, out)
            shine = np.where((where & (e < 0))[..., None], colour if glow else 0, shine)
        shine = np.zeros_like(p)
        pane = room.mean() * V(.62, .78, 1.)
        mid = side * r.uniform(75, 125)
        if r.random() < .5:                                                 # a window, with a curtain drawn to one side
            sky = pane * r.uniform(1.6, 3.6)
            wood_ = V(.62, .61, .58) * r.choice([.35, 1.])
            patch(back, mid - 62, -112, mid + 62, 22, wood_, 5)
            for i in (0, 1):
                patch(back, mid - 57 + 59 * i, -107, mid - 2 + 59 * i, 17, sky, 0, True)
            for i in range(5):                                              # houses across the way
                a = mid - 57 + 23 * i
                patch(back & (np.abs(x - mid) < 57) & (np.abs(x - mid) > 2), a, r.uniform(-70, 0), a + r.uniform(14, 23), 17, sky * r.uniform(.3, .6), 0, True)
            fold = .8 + .2 * np.sin(x * .55 + 1.5 * np.sin(x * .13))
            side_ = r.choice([-1, 1])
            cloth = np.array([[.40, .38, .34], [.17, .20, .25], [.36, .30, .25]][r.integers(3)], F32)
            e = back & (np.abs(x - mid - side_ * 60) < 24 + 2 * np.sin(y * .02)) & (y > -122) & (y < 90)
            out, shine = np.where(e[..., None], cloth * fold[..., None], out), np.where(e[..., None], sky * cloth * .25 * fold[..., None], shine)
        else:                                                               # a door in its frame
            tone = np.array([[.27, .19, .13], [.60, .59, .56], [.36, .25, .16]][r.integers(3)], F32)
            patch(back, mid - 52, -98, mid + 52, 200, tone * 1.25, 4)
            patch(back, mid - 45, -91, mid + 45, 200, tone * .5)
            patch(back, mid - 44, -90, mid + 44, 200, tone)
            for a, b in ((-78, -10), (4, 90)):
                patch(back, mid - 30, a, mid + 30, b, tone * .93, 1.5)
            patch(back, mid - side * 38 - 5, 8, mid - side * 38 + 5, 11, V(.5, .5, .5), 2)
        mid = -side * r.uniform(95, 150)
        if r.random() < .6:                                                 # a wardrobe or a shelf of books
            w, high = r.uniform(38, 60), r.uniform(-85, 5)
            tone = np.array([[.30, .21, .14], [.55, .53, .50], [.13, .12, .12]][r.integers(3)], F32)
            patch(back, mid - w, high, mid + w, 200, tone, 9)
            if r.random() < .5:
                patch(back, mid - .6, high, mid + .6, 200, tone * .4)
            else:
                for a in np.arange(high + 4, 110, 33):
                    patch(back, mid - w + 3, a, mid + w - 3, a + 29, tone * .35)
                    b = mid - w + 4
                    while b < mid + w - 14:
                        c = r.uniform(3, 8)
                        if r.random() < .8:
                            patch(back, b, a + r.uniform(4, 11), b + c, a + 29, V(*(r.uniform(.06, .5) * r.uniform(.65, 1.2, 3))))
                        b += c + .4
        elif r.random() < .7:                                               # a picture
            a, b, c = r.uniform(16, 30), r.uniform(16, 34), r.uniform(-60, -30)
            patch(back, mid - a, c - b, mid + a, c + b, V(.05, .05, .05), 3)
            patch(back, mid - a + 2, c - b + 2, mid + a - 2, c + b - 2, V(*(r.uniform(.15, .55) * r.uniform(.75, 1.2, 3))))
        # light: the lamp, and what the walls throw back
        to = lamp + V(0, 22, 0) - p
        far2 = (to * to).sum(-1)
        normal = np.where(face == 0, -to[..., 2] * -1, np.where(face == 1, np.abs(to[..., 1]), np.abs(to[..., 0])))
        lit = .50 + .75 * np.abs(normal) / np.sqrt(far2) * 150 ** 2 / (far2 + 100 ** 2)
        corner = np.sort(np.stack([np.abs(far - z), np.minimum(np.abs(y - top), np.abs(floor - y)), np.minimum(np.abs(x - left), np.abs(right - x))], 2), 2)[..., 1]
        lit = lit * (1 - .30 * np.exp(-corner / 18))
        out = out * room * lit[..., None] + shine
        a, b = ((44, 8), (23, 23), (19, 19))[r.integers(3)]
        bulb = box(x - lamp[0], z - lamp[2], a, b, 18.9 if a == 19 else 3) if a != 44 else np.minimum(box(x - lamp[0], z - lamp[2] - 8, 52, 2.2, 2), box(x - lamp[0], z - lamp[2] + 8, 52, 2.2, 2))
        on = (smooth(-bulb, -2, 2) * ((face == 1) & (y < 0)))[..., None]
        out = out * (1 - on) + on * room / room.mean() * V(1, 1, .98) * 3.8
        return out.astype(F32)

    # -- the viewer --

    def person(self, wide):
        r, C, D = self.rng, self.C, self.D
        self.parts = parts = []
        wide = wide and r.random() < .85                                    # otherwise the photo was cropped
        g, build = r.choice([-1, 1]), r.uniform(.88, 1.04)
        skin = V(.50, .335, .25) * r.choice([1.05, .95, .8, .55], p=[.35, .35, .2, .1])
        cloth = np.array([[.035, .038, .05], [.09, .09, .095], [.05, .075, .06], [.22, .21, .20], [.17, .045, .04], [.46, .45, .43], [.07, .10, .17], [.30, .25, .18]][r.integers(8)], F32)
        hair = V(.022, .018, .016) * r.uniform(.8, 1.6) if r.random() < .85 else V(.10, .058, .032)
        # the phone faces what it takes, and leans with the photo
        P = turn("y", math.degrees(math.atan2(C[0], D))) @ turn("x", -math.degrees(math.atan2(C[1], D))) @ roll_(math.degrees(self.roll))
        P = P.astype(F32)
        a, b = (15.2, 7.4) if wide else (7.4, 15.2)
        cx, cy = g * (a / 2 - 1.7), b / 2 - 1.7
        self.shell = np.array([[.33, .33, .35], [.24, .29, .33], [.40, .56, .76], [.17, .17, .18], [.20, .28, .42], [.50, .47, .68], [.52, .68, .56]][r.integers(7)], F32)       # nothing like skin: dark lenses on that make a face
        self.kind, self.g = r.integers(3) if wide else 1, g                   # upright only the two in a row: three make a face
        phone = Part("phone", P).slab((cx, cy, .45), (a / 2, b / 2, .45), .42)
        if self.kind == 0:
            phone.slab((1.15 * g, 1.3, 0), (2.05, 2.05, .22), .2)
        elif self.kind == 1:
            phone.slab((0 if not wide else 1.3 * g, 1.3 if not wide else 0, 0), (1.05, 2.35, .22) if not wide else (2.35, 1.05, .22), .2)
        else:
            phone.egg((1.3 * g, 1.3, .15), (2.75, 2.75, .5))
        parts.append(phone.done())
        # hands
        big, wrists = build * .97, {}
        lone = r.random() < .4
        first = g if wide and lone else r.choice([-1, 1])
        for e in ([first] if lone else [first, -first]):
            h = Part("skin", P)
            jig = lambda q: r.uniform(-q, q)
            if wide:
                edge, low = cx + e * a / 2, 2.7 * (e != g)                  # keeps clear of the lens
                flex = [(32 + jig(6), 62 + jig(8), 20 + jig(8)) for _ in range(4)]
                wrists[e] = hand(h, (0, 0, 0), (e * .12, -.50 + jig(.12), -.86), (e, 0, -.30), e, flex, .05 + jig(.03), big, anchor=(edge + e * (.75 + .25 * low), cy - 1.2 + low + jig(.5), -.75), thumb=((edge + e * 1.2, cy - 1. + low, 2.6), (edge - e * 2, cy - 1.8 + low, 2.)))
            else:
                edge = cx + e * a / 2
                if e == first:
                    flex = [(3 + 3 * i + jig(4), 22 + 7 * i + jig(5), 45 + jig(8)) for i in range(4)]
                    wrists[e] = hand(h, (cx + e * 4.7, cy + 4.6 + jig(.5), -.85), (-e * .86, -.50 + jig(.10), -.10), (e * .22, .1, -1), e, flex, .04 + jig(.02), big, thumb=((edge + e * 1.1, cy + 1.6, .6), (edge + e * .5, cy - 1.8, 1.2)))
                else:                                                       # the other hand reaches behind for the shutter
                    flex = [(8, 18, 10)] + [(55 + jig(8), 75 + jig(8), 40)] * 3
                    wrists[e] = hand(h, (edge + e * (.6 + jig(.8)), cy + 6 + jig(1), 8.5), (-e * .40, -.45, -.8), (e * .55, -.75, -.3), e, flex, .05, big)
            wrists[e] = P @ wrists[e]
            parts.append(h.done())
        # head, straight behind the phone as the lens sees it, so that the phone hides the eyes
        z = r.uniform(31, 37)
        s = (2 * D + z - 9) / (2 * D)
        q = P @ V(cx, cy, 0)
        tilt = math.degrees(self.roll) * .35 + r.uniform(-6, 6)
        H = roll_(tilt) @ turn("y", r.uniform(-9, 9)) @ turn("x", r.uniform(-4, 6))
        at = V(q[0] * s + r.uniform(-.8, .8), (q[1] - (b / 2 if wide else 3.4)) * s + (4.6 if wide else 3.) + r.uniform(-.5, .6), z)      # the eyes are at its y = 0
        self.at, m = at, build * .97 + .03
        head = Part("skin", H, at)
        head.egg((0, -3.2, .8), (7.2 * m, 8.6, 9.2)).egg((0, 5., -2.4), (5.5 * m, 6.2, 6.2), 4.).rod((0, 9.6, -5.8), (0, 9.4, -5.2), 1.9, None, 3.)
        head.egg((3.9 * m, 3.3, -5.), (2.6, 2.4, 2.6), 2.5).egg((-3.9 * m, 3.3, -5.), (2.6, 2.4, 2.6), 2.5)
        for e in (-1, 1):
            head.egg((e * 3.1, .1, -9.2), (1.9, 1.3, 1.7), 1.2, True)
            head.egg((e * 7.35 * m, 1.6, 1.2), (.9, 3.1, 1.9), .5, turned=(roll_(e * 9) @ turn("y", -e * 28)).astype(F32))
        head.rod((0, .2, -8.2), (0, 3.6, -9.7), .75, 1.05, 1.1)
        head.rod((0, 7, 2.6), (0, 19, 5.), 5.4 * m, 5.9 * m, 2.)
        parts.append(head.done())
        style = r.choice(["short", "long", "bun", "cap", "hood"], p=[.44, .24, .08, .12, .12])
        lock, f1 = r.uniform(0, 6, 3), r.uniform(.8, 1.2)
        strands = lambda p: .15 * np.sin(p[:, 0] * 2.1 * f1 + lock[0] + 1.6 * np.sin(p[:, 1] * .45 + lock[1])) * np.sin(p[:, 1] * .7 + p[:, 2] * .9 + lock[2]) + .09 * np.sin(p[:, 0] * 4.3 + p[:, 2] * 3.1 + p[:, 1] * .8)
        top = Part("hair", H, at, strands)
        part = r.uniform(-3, 3)
        top.egg((0, -4.3, 1.6), (8.2 * m, 9.4, 9.9) if style not in ("cap", "hood") else (7.7 * m, 8.8, 9.3))
        if style in ("long", "bun"):
            top.egg((part, 4.5, -11), (6.6, 9.6, 8.), 1.2, True)
        else:
            top.egg((part * .5, 5.4, -10.5), (7.4 * m, 9.6, 10.5), .8, True).egg((0, 13, 1), (11, 10.5, 12), .8, True)
        for i in range(5 * (style != "cap")):                               # the fringe
            x = (i - 2) * 2.5 + r.uniform(-.6, .6)
            top.rod((x * .8, -3.6 - 9.4 * math.sqrt(max(0, .48 - (x * .8 / 8.2) ** 2)), -5.5), (x * 1.18 + r.uniform(-.8, .8), -4.4 + r.uniform(-1.3, 1.) + .25 * abs(x), -8.6 + .10 * x * x), 1.5, .75, 1.)
        for _ in range(9 * (style in ("short", "long"))):                   # and tufts
            q = unit(V(r.uniform(-1, 1), r.uniform(-1.1, -.2), r.uniform(-.7, .4)))
            c, way = q * V(6.7 * m, 7.8, 8.2) + V(0, -4.3, 1.6), V(r.uniform(-1, 1), r.uniform(-.2, 1), r.uniform(-1, .2))
            top.rod(c, c + unit(way - q * float(q @ way)) * r.uniform(2, 3.4), 2.1, 1., 1.4)        # lying along the skull
        if style == "long":
            low = r.uniform(20, 32)
            for e in (-1, 1):                                               # sheets of it down each side, over the shoulder or behind
                front, out_ = r.uniform(-7, 1), r.uniform(-.5, 3)
                for i in range(5):
                    u = i / 4
                    x, z_ = e * (6.6 + 1.9 * math.sin(u * 2.6) - 2.2 * u * u) * m, 6 - 9.5 * u
                    mid_ = (x * 1.14 + e * out_ * .4, 9 + r.uniform(-1, 1), z_ + front * .3)
                    top.rod((x * .92, -5, z_), mid_, 2.1, 2.3, 2.6).rod(mid_, (x * 1.12 + e * out_ + r.uniform(-.8, .8), low + r.uniform(-3, 2), z_ * .7 + front), 2.3, 1.1, 2.6)
            top.egg((0, 6, 6), (8.6 * m, 14, 5), 2.)
        if style == "bun":
            top.egg((r.uniform(-1, 1), -15.2, 4), (3.7, 3.3, 3.7), .8)
        if style == "cap":
            parts.append(Part("hat", H, at).egg((0, -5.2, 1.2), (8.6 * m, 9., 10.3)).egg((0, 5.4, 0), (14, 9.6, 14), .3, True).egg((0, -6.8, -11.5), (6.7, .9, 7.8), .8).done())
        parts.append(top.done())
        # clothes: the trunk hangs from the neck and leans a little
        lean, drop = r.uniform(-3, 3), r.uniform(-2.2, 2.2)
        nk = H @ V(0, 16.5, 5.5) + at
        long_ = r.random() < .72 or style == "hood"
        f1, f2, lock = r.uniform(.8, 1.2), r.uniform(.8, 1.2), r.uniform(0, 6, 3)

        def folds(p):
            x, y, z = p[:, 0], p[:, 1], p[:, 2]
            w = 1.7 * np.sin(x * .13 * f1 + lock[0]) + 1.1 * np.sin(y * .21 * f2 + lock[1] + z * .1)
            a = np.sin(y * .46 * f1 + x * .34 * f2 + 1.5 * w)
            deep = smooth(np.sin(x * .16 + lock[2] + .8 * w) * np.sin(y * .12 * f2 + lock[0] + z * .07), -.3, .8)
            return deep * (.60 * a * np.abs(a) + .22 * np.sin(x * .8 - y * .55 + 2.1 * w))
        body = Part("cloth", rough=folds)
        X, Y, Z = nk
        sh = {e: V(X + lean * .3 + e * 16.5 * build, Y + 4. + e * drop, Z + 1) for e in (-1, 1)}
        body.egg((X + lean, Y + 28, Z), (18.5 * build, 30, 11.5))
        for e in (-1, 1):
            body.rod((X + e * 3.5, Y + .3, Z + 1.2), sh[e] - V(e * 1.5, .5, 0), 4.2, 5.3 * build, 5.)
            pole = (e * r.uniform(.35, .95), 1., r.uniform(-.25, .1))
            if e in wrists:
                w = wrists[e]
                el = elbow(sh[e], w, 28 * build, 25 * build, pole)
                body.rod(sh[e], el, 5.9 * build, 5.0 * build, 3.)
                cuff = el + (w - el) * (.93 if long_ else .02)
                if long_:
                    body.rod(el, cuff, 5.2 * build, 3.9 * build, 1.5).rod(cuff - unit(w - el) * 1.6, cuff, 3.7 * build, 3.45 * build, .4)
                parts.append(Part("skin").rod(el, w, 4.1 * build, 2.55 * build).done())
            else:
                body.rod(sh[e], sh[e] + V(e * 5, 27, 2), 5.9 * build, 5. * build, 3.)
        neckline = r.random() < .5
        if style == "hood":
            parts.append(Part("cloth", H, at, lambda p: .5 * folds(p)).egg((0, -2.6, 1.6), (10., 12.4, 13.)).rod((0, 5, 3.5), (0, 17, 6), 9.4, 10.5, 4.).egg((0, 3., -13), (7.4, 14.5, 13.5), 1.6, True).done())
        elif neckline and long_:                                            # a hood hanging down the back, or a collar
            body.rod((X - 7, Y + 1, Z - 1), (X, Y + 6, Z - 7), 2.0, 2.0, 1.2).rod((X + 7, Y + 1, Z - 1), (X, Y + 6, Z - 7), 2.0, 2.0, 1.2).rod((X - 7.5, Y, Z), (X + 7.5, Y, Z + 5), 2.8, 2.8, 1.5)
        else:
            body.egg((X, Y - 1.5, Z - 5), (6.4, 6.2, 9), .8, True)
        parts.append(body.done())
        self.tones = dict(skin=skin, hair=hair, cloth=cloth, hat=np.array([[.03, .03, .035], [.20, .05, .045], [.04, .06, .12]][r.integers(3)], F32), phone=self.shell)

    def photo(self, me, back):
        """Somebody's own picture in place of the viewer: cut out it stands in the room, otherwise it is the room."""
        (w, h), k, dev, D = self.size, self.size[0] / (self.dev.w + 6), self.dev, self.D
        cut = me.getextrema()[3][0] < 255
        aspect, tilt = me.width / me.height, .35 * self.roll
        x0, y0 = float(self.C[0]), float(self.C[1])
        if dev.bare:                                                        # as large as somebody at that distance
            tall = (52 if cut else 62) * D / (2 * D + 34)
            tall = max(tall, (dev.h / 2 + .6 - y0) / .7)
            y0 += .2 * tall
        else:
            tall = max(.8 * dev.h, .45 * dev.w / aspect) if cut else dev.h + 1
            tall += abs(math.sin(tilt)) * min(tall * aspect, dev.w)          # no corner of it may come up from below
            spare = .2 * dev.w if cut else max(0, tall * aspect - dev.w) / 2
            x0 = float(np.clip(x0, -spare, spare))
            y0 = tall / 2 + .5 - .3 * dev.h if cut else 0
        size = max(2, round(tall * aspect * k)), max(2, round(tall * k))
        im = np.asarray(me.resize(size, Image.LANCZOS))
        tex, a = linear(im[..., :3]), im[..., 3:].astype(F32) / 255
        tex = tex * self.light * 1.5 * float(np.clip(.2 / max(1e-4, (tex.mean(2) * a[..., 0]).sum() / max(1, a.sum())), .5, 2.5))
        y, x = np.mgrid[0:h, 0:w].astype(F32)
        x, y = (x + .5) / k + self.x0 - x0, (y + .5) / k + self.y0 - y0
        c, s = math.cos(tilt), math.sin(tilt)
        u, v = (x * c + y * s) * k + size[0] / 2 - .5, (y * c - x * s) * k + size[1] / 2 - .5
        cover = look(a, u, v)[..., 0] * np.clip(np.minimum(u, size[0] - 1 - u) + 1, 0, 1) * np.clip(np.minimum(v, size[1] - 1 - v) + 1, 0, 1)
        if not cut:                                                         # past its sides the wall goes on
            n = max(1, size[1] * 3 // 5)
            back = np.broadcast_to(np.median(np.concatenate([tex[:n, 0], tex[:n, -1]]), 0), back.shape).astype(F32)
            cover = cover * smooth(np.minimum(u, size[0] - 1 - u), 0, .12 * size[0])
        return look(tex, u, v), cover.astype(F32), np.where(cover > .5, 34, 230 if cut else 60).astype(F32), back

    def render(self):
        w, h = self.size
        out, cover, deep = np.zeros((h, w, 3), F32), np.zeros((h, w), F32), np.full((h, w), 230., F32)
        # a coarse grid of distances first: good enough to get near, and for soft shade
        cell, lo = self.cell, V(self.at[0] - 52, self.at[1] - 34, -8)
        axes = [np.arange(n) * cell + o for n, o in zip((53, 46, 34), lo)]
        self.lo, self.grid = lo, np.empty([a.size for a in axes], F32)

        def slab(i):
            at = np.stack(np.meshgrid(axes[0][i:i + 9], axes[1], axes[2], indexing="ij"), 3).astype(F32)
            for j in range(0, 46, 12):
                for k in range(0, 34, 12):
                    q = at[:, j:j + 12, k:k + 12]
                    self.grid[i:i + 9, j:j + 12, k:k + 12] = nearest(self.parts, q.reshape(-1, 3)).reshape(q.shape[:3])
        rays, n = self.d.reshape(-1, 3), 96
        start = np.full(len(rays), 2 * self.D - 6, F32)

        def approach(i):
            live = np.arange(i, min(i + 24000, len(rays)))
            t, end = start[live], np.full(live.size, np.inf, F32)
            left = np.arange(live.size)
            for _ in range(40):
                e = self.rough_far(self.eye + t[left, None] * rays[live[left]]) - .8 * cell
                near = e < .05
                end[left[near]] = t[left[near]]
                t[left] += np.maximum(e, .05)
                left = left[~near & (t[left] < 2 * self.D + 58)]
                if not left.size:
                    break
            end[left] = t[left]
            start[live] = end

        def tile(at):
            i, j = at
            t, d = start.reshape(h, w)[i:i + n, j:j + n], self.d[i:i + n, j:j + n]
            y, x = np.nonzero(np.isfinite(t))
            if not y.size:
                return
            t, d, live, hit = t[y, x], d[y, x], np.arange(y.size), np.zeros(y.size, bool)
            for i_ in range(90):
                e = nearest(self.parts, self.eye + t[live, None] * d[live])
                t[live] += e * .9
                hit[live[e < (.03 if i_ < 89 else .3)]] = True
                live = live[(e >= .03) & (t[live] < 2 * self.D + 60)]
                if not live.size:
                    break
            if hit.any():
                p = self.eye + t[hit, None] * d[hit]
                y, x = y[hit] + i, x[hit] + j
                out[y, x], cover[y, x], deep[y, x] = self.shade(p, d[hit]), 1, p[:, 2]
        for i in range(0, 53, 9):                                           # threads only get in each other's way here
            slab(i)
        for i in range(0, len(rays), 24000):
            approach(i)
        for i in range(0, h, n):
            for j in range(0, w, n):
                tile((i, j))
        c = np.pad(cover, 1)                                                # chinks a single dot wide are closed
        l, r_, u, v = c[1:-1, :-2], c[1:-1, 2:], c[:-2, 1:-1], c[2:, 1:-1]
        y, x = np.nonzero((cover == 0) & (l * r_ + u * v > 0))
        p, q = np.pad(out, ((1, 1), (1, 1), (0, 0))), np.pad(deep, 1)
        for dy, dx in ((1, 0), (1, 2), (0, 1), (2, 1)):
            on = c[y + dy, x + dx] > 0
            out[y[on], x[on]], deep[y[on], x[on]] = p[y[on] + dy, x[on] + dx], q[y[on] + dy, x[on] + dx]
        cover[y, x] = 1
        return out, cover, deep

    def rough_far(self, p):
        """Distance to the viewer from the coarse grid."""
        q = (p - self.lo) / self.cell
        top = np.array(self.grid.shape, F32) - 1.001
        c = np.clip(q, 0, top)
        i = c.astype(np.int32)
        f = c - i
        _, b, a = self.grid.shape
        at, g = (i[:, 0] * b + i[:, 1]) * a + i[:, 2], self.grid.ravel()
        x, y, z = f[:, 0], f[:, 1], f[:, 2]
        row = lambda o: g[at + o] * (1 - z) + g[at + o + 1] * z
        d = (row(0) * (1 - y) + row(a) * y) * (1 - x) + (row(a * b) * (1 - y) + row(a * b + a) * y) * x
        return d + size_(q - c) * self.cell

    def shade(self, p, d):
        parts = self.parts
        here, who = nearest(parts, p, True)
        q = .06
        nrm = unit(np.stack([nearest(parts, p + V(*e)) - here for e in ((q, 0, 0), (0, q, 0), (0, 0, q))], 1) + 1e-9)
        base, gloss = np.zeros_like(p), np.zeros(len(p), F32)
        for i, part in enumerate(parts):
            m = who == i
            if m.any():
                base[m], gloss[m] = self.paint(part, part.inside(p[m]))
        air = np.ones(len(p), F32)                                          # how open the place is
        for s, v, f in ((.8, .32, lambda a: nearest(parts, a)), (2.6, .26, self.rough_far), (7., .14, self.rough_far)):
            air -= v * np.clip(1 - f(p + nrm * s) / s, 0, 1)
        room, glow = self.light, self.glow
        to = self.lamp_ - p
        far = size_(to)
        to = to / far[:, None]
        facing = np.einsum("ij,ij->i", nrm, to)
        sun = np.clip((facing + .25) / 1.25, 0, 1)
        go = sun > .01
        if go.any():
            sun[go] *= self.shadow(p[go] + nrm[go] * .8, to[go])
        up = -(nrm @ V(*self.down))
        soft = (.60 + .26 * up - .34 * nrm[:, 2]) * air
        light = room * (soft + .95 * sun)[:, None]
        # the screen is a lamp too: its size over the square of the distance
        v = V(-self.C[0], -self.C[1], -self.D) - p
        far = size_(v)
        v = v / far[:, None]
        area = self.dev.w * self.dev.h
        form = np.clip(np.einsum("ij,ij->i", nrm, v), 0, 1) * np.abs(v[:, 2]) * area / (math.pi * far * far + area)
        light = light + glow * (form * air)[:, None]
        out = base * light
        half = unit(to - d)
        shine = np.clip(np.einsum("ij,ij->i", nrm, half), 0, 1)
        edge = .04 + .6 * np.clip(1 + np.einsum("ij,ij->i", nrm, d), 0, 1) ** 4
        r = d - 2 * np.einsum("ij,ij->i", nrm, d)[:, None] * nrm            # what the smooth parts mirror: the dim room, the lit screen
        seen = room * (.35 + .35 * np.clip(-r[:, 1], 0, 1))[:, None] + glow * (.8 * smooth(np.einsum("ij,ij->i", r, v), .80, .95))[:, None]
        return out + (gloss * edge)[:, None] * seen + room * (gloss * .35 * shine ** 40 * (sun > .05))[:, None]

    def shadow(self, p, way):
        s, t = np.ones(len(p), F32), np.full(len(p), 1.2, F32)
        for _ in range(9):
            e = self.rough_far(p + t[:, None] * way)
            s = np.minimum(s, np.clip(.45 + 4 * e / t, 0, 1))
            t += np.clip(e, .8, 7)
        return s

    def paint(self, part, q):
        """Colour and gloss of a part, at points in its own frame."""
        tone, n = self.tones[part.stuff], len(q)
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        if part.stuff == "hair":
            return np.repeat(tone[None], n, 0), np.full(n, .5, F32)
        if part.stuff == "phone":
            out, g = np.repeat(tone[None], n, 0), self.g
            back = z < .3
            lens = [(0, 0), (0, 2.6), (2.3 * g, 1.3)] if self.kind == 0 else [(0, 0), (2.6 * g, 0) if part.slabs[0][1][0] > 5 else (0, 2.6)] if self.kind == 1 else [(0, 0), (2.6 * g, 0), (0, 2.6), (2.6 * g, 2.6)]
            c, h, _ = part.slabs[0]
            out[box(x - c[0], y - c[1], h[0], h[1], 1.) > -.22] = .25 * tone + .42      # its metal frame
            bump = z < -.08
            out[bump] *= .72
            if self.kind == 2:                                              # one big round window over all of them
                out[back & (np.hypot(x - 1.3 * g, y - 1.3) < 2.5)] = V(.03, .03, .034)
            for a, b in lens:
                e = np.hypot(x - a, y - b)
                out[back & (e < .92)] = .20 * tone + .05
                out[back & (e < .74)] = V(.006, .006, .008)
                out[back & (np.hypot(x - a + .22, y - b + .24) < .16)] = V(.30, .34, .44)
            return out, np.full(n, .9, F32)
        if part.stuff == "skin":
            return np.repeat(tone[None], n, 0), np.full(n, .35, F32)
        return np.repeat(tone[None], n, 0), np.full(n, .05, F32)

    def __call__(self, X, Y, move=None):
        """move: how far the lens has gone since (x, y in cm); what is held goes with it, the rest lags behind."""
        u, v = (X - self.x0) * self.K, (Y - self.y0) * self.K
        if move is not None:
            a, b = F32(move[0] * self.K), F32(move[1] * self.K)
            f = look(self.along, (u - .85 * a) / 2, (v - .85 * b) / 2)[..., 0]
            u, v = u - a * f, v - b * f
        return look(self.im, u, v)


# ---- the screen in a bowl of water; centimetres, y up from the desk, z towards the viewer ----

def dot(a, b):
    return (a * b).sum(-1)


def mirrored(d, n):
    return d - 2 * dot(d, n)[..., None] * n


def pick(rng, *rows):
    return np.array(rows[rng.integers(len(rows))], F32)


def fresnel(c, n):
    """Share of light reflected at the surface of something of refractive index n."""
    c = np.clip(c, .01, 1)
    g = np.sqrt(n * n - 1 + c * c)
    return .5 * ((c - g) / (c + g)) ** 2 + .5 * ((g - n * n * c) / (g + n * n * c)) ** 2


class Bowl:
    """Both walls are r^2 = p s + q s^2, s the height above their lowest point: that covers cones, paraboloids and spheres."""

    def __init__(self, rng):
        self.R, self.H, self.lip = rng.uniform(6.0, 7.5), rng.uniform(4.6, 5.9), rng.uniform(.11, .17)
        self.foot = rng.uniform(.8, 1.1)
        q = rng.uniform(-.75, .35)
        self.walls = []
        for r, low in ((self.R - .85 * self.lip, .62), (self.R + .85 * self.lip, .28)):
            h = self.H - low
            self.walls.append(((r * r - q * h * h) / h, q, low))
        self.rf = float(self.radius(1, self.foot)) - .06

    def radius(self, wall, y):
        p, q, low = self.walls[wall]
        return np.sqrt(np.maximum(p * (y - low) + q * (y - low) ** 2, 0))

    def normal(self, wall, P):
        p, q, low = self.walls[wall]
        n = unit(np.stack([P[..., 0], -(p + 2 * q * (P[..., 1] - low)) / 2, P[..., 2]], -1))
        return n if wall else -n

    def hit(self, o, d, rim=True):
        """Distance, and what is there: 0 inside, 1 outside, 2 foot, 3 rim, -1 nothing."""
        o = np.broadcast_to(o, d.shape)
        (ox, oy, oz), (dx, dy, dz) = np.moveaxis(o, -1, 0), np.moveaxis(d, -1, 0)
        far, kind = np.full(d.shape[:-1], 1e9, F32), np.full(d.shape[:-1], -1, np.int8)
        flat, across, start = dx * dx + dz * dz, ox * dx + oz * dz, ox * ox + oz * oz
        for i, (p, q, low, y0, y1) in enumerate([w + (y, self.H) for w, y in zip(self.walls, (.62, self.foot))] + [(0, 0, 0, 0, self.foot)]):
            s = oy - F32(low)
            a, b, c = flat - F32(q) * dy * dy, across - F32(q) * s * dy - F32(p / 2) * dy, start - F32(p) * s - F32(q) * s * s - F32(self.rf ** 2 if i == 2 else 0)
            a = np.where(np.abs(a) < 1e-6, F32(1e-6), a)
            root = b * b - a * c
            ok = root > 0
            root = np.sqrt(np.maximum(root, 0))
            for sign in (-1, 1):
                t = (-b + sign * root) / a
                y = oy + t * dy
                on = ok & (t > .02) & (t < far) & (y > y0) & (y < y1)
                far, kind = np.where(on, t, far), np.where(on, np.int8(i), kind)
        if rim:                                         # a torus, felt for step by step
            t = np.where(np.abs(dy) > .05, (self.H + np.sign(oy - self.H) * self.lip - oy) / np.where(np.abs(dy) > .05, dy, 1), -1)
            x, z = ox + t * dx, oz + t * dz
            near = np.nonzero((t > 0) & (np.abs(np.hypot(x, z) - self.R) < 2.2 * self.lip / np.maximum(np.abs(dy), .05)))
            if near[0].size:
                t, o, d = np.maximum(t[near] - .1, 0), o[near], d[near]
                for _ in range(22):
                    P = o + t[:, None] * d
                    e = np.hypot(np.hypot(P[:, 0], P[:, 2]) - F32(self.R), P[:, 1] - F32(self.H)) - F32(self.lip)
                    t = t + e
                on = (e < .008) & (t < far[near])
                far[near], kind[near] = np.where(on, t, far[near]), np.where(on, np.int8(3), kind[near])
        return far, kind


def keycaps(k=24):
    """Heights of the keyboard, in the layout keyboard(29.5, 11.6, .9, 1.9) draws, with 2 cm of nothing round it."""
    im = Image.new("L", (int(33.5 * k), int(15.6 * k)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([2 * k, 2 * k, 31.5 * k, 13.6 * k], .6 * k, 110)
    y = 2.9
    for names, widths in zip(KEYS, WIDE):
        x, h = 2 + (29.5 - 14.5 * 1.9) / 2, 1.9 * (.55 if names[0] == "esc" else 1)
        for w in widths:
            for i in range(6):                          # sloping sides
                e = i * .035
                d.rounded_rectangle([(x - .07 + e) * k, (y - .05 + e * .6) * k, (x + w * 1.9 - .19 - e) * k, (y + h - .15 - e * 1.5) * k], .2 * k, 125 + 20 * i)
            x += w * 1.9
        y += h
    return np.asarray(im.filter(ImageFilter.GaussianBlur(.7)), F32)[..., None] / 255 * 2.0, k


def planks(rng, k=40, w=74, h=62):
    """A desk top to be seen from close by: lines that run on, bend a little, and pores."""
    y, x = np.mgrid[0:h * k:2, 0:w * k:4].astype(F32) / k
    tone, coarse = wood(rng, 1, 40, 40)[0].mean((0, 1)), lambda n: np.interp(np.arange(4000) / 4000 * n, np.arange(n), rng.standard_normal(n)).astype(F32)
    way = y + .5 * noise(rng, *y.shape, 500) + .12 * noise(rng, *y.shape, 150) + 6
    line = sum(a * coarse(n)[np.clip(way / (h + 12) * 3999, 0, 3999).astype(np.int32)] for n, a in ((45, .09), (300, .07), (1300, .06)))
    pore = np.asarray(Image.fromarray(rng.standard_normal((h * k // 2, w * k // 28), F32)).resize((x.shape[1], x.shape[0]), Image.BICUBIC))
    line = line + .05 * noise(rng, *y.shape, 120) - .16 * np.clip(pore - 1.5, 0, 1)
    pic = tone * np.exp(line * (.2 if tone[2] > .5 else 1))[..., None] ** np.array([.85, 1, 1.15], F32)
    return scaled(pic, w * k, h * k), k


def bowl(screen, rng):
    """The screen as it is mirrored in a bowl of water standing before it. Linear light in, linear light out."""
    W, H = 2000, 1500
    aspect = screen.shape[1] / screen.shape[0]
    pot = Bowl(rng)
    level = rng.uniform(.70, .84) * pot.H
    edge = float(pot.radius(0, level))
    # colours: inside, outside, rim, how speckled, a painted line
    inner, outer, lipc, speck, line = [
        ([.36, .29, .19], [.13, .055, .04], [.42, .33, .24], .05, None), ([.055, .075, .105], [.045, .06, .085], [.20, .13, .08], .35, None),
        ([.60, .60, .56], [.62, .62, .59], [.60, .60, .57], 0, [.03, .06, .22]), ([.30, .38, .31], [.27, .36, .29], [.30, .20, .12], .10, None),
        ([.045, .040, .038], [.05, .043, .04], [.22, .13, .07], .5, None), ([.62, .56, .44], [.24, .30, .34], [.40, .27, .16], .25, None)][rng.integers(6)]
    inner, outer, lipc = (np.array(c, F32) for c in (inner, outer, lipc))
    # the camera
    up, yaw, far = math.radians(rng.uniform(30, 38)), math.radians(rng.uniform(-9, 9)), rng.uniform(20, 25)
    F = F32(rng.uniform(.80, .90) * W * far / (2 * pot.R))
    aim = np.array([rng.uniform(-1, 1), pot.H * .75, rng.uniform(1.6, 2.6)])
    C = (aim + far * np.array([math.sin(yaw) * math.cos(up), math.sin(up), math.cos(yaw) * math.cos(up)])).astype(F32)
    ahead = unit(aim - C)
    right = unit(np.cross(ahead, [math.sin(math.radians(rng.uniform(-3, 3))), 1, 0]))
    down = np.cross(ahead, right)
    ahead, right, down = (v.astype(F32) for v in (ahead, right, down))

    def rays(x, y):
        return unit(ahead + ((x - W / 2) / F)[..., None] * right + ((y - H / 2) / F)[..., None] * down)
    # stand the screen where the water shows it
    back = -rng.uniform(29, 35)
    a, r = np.meshgrid(np.linspace(0, 2 * np.pi, 73), np.linspace(.02, .97, 24) * edge)
    P = np.stack([r * np.cos(a), np.full(a.shape, level), r * np.sin(a)], -1).astype(F32)
    d = unit(P - C) * np.array([1, -1, 1], F32)
    free = (pot.hit(P, d)[1] < 0) & (pot.hit(C, unit(P - C))[0] > np.sqrt(dot(P - C, P - C)) - .05)
    P = (P + ((back - P[..., 2]) / d[..., 2])[..., None] * d)[free]
    (x0, x1), (y0, y1) = (np.percentile(P[:, i], (1, 99)) for i in (0, 1))
    shape = float(np.clip(aspect, .5, 2.4))
    sw = min(rng.uniform(.92, 1.04) * (x1 - x0), rng.uniform(1.06, 1.16) * (y1 - y0) * shape)
    sh = sw / shape
    cx, cy = (x0 + x1) / 2, y1 - .48 * sh                    # the top of it, near the viewer, had better show
    # what it shows, no finer than the lens and the picture can tell
    pw, ph = (1500, round(1500 / shape)) if shape > 1 else (round(1500 * shape), 1500)
    fit = min(pw / screen.shape[1], ph / screen.shape[0])
    a = scaled(screen, max(2, round(screen.shape[1] * fit)), max(2, round(screen.shape[0] * fit)), Image.LANCZOS if fit > .5 else Image.BOX)
    tex = np.empty((ph, pw, 3), F32)
    tex[:] = np.median(np.concatenate([screen[0], screen[-1], screen[:, 0], screen[:, -1]]), 0)
    x, y = max(0, (pw - a.shape[1]) // 2), max(0, (ph - a.shape[0]) // 2)
    a = np.maximum(a[:ph, :pw], 0)
    tex[y:y + a.shape[0], x:x + a.shape[1]] = a
    tex = blur(tex, rng.uniform(.8, 1.3))
    white = max(float(np.percentile(tex[::4, ::4].max(2), 99.5)), .02)
    soft, softer = (blur(np.pad(tex, ((ph // 4,) * 2, (pw // 4,) * 2, (0, 0))), s * pw / sw)[::4, ::4] for s in (.5, 2.4))
    warm = pick(rng, [1.25, 1, .66], [1.15, 1, .78], [1.02, 1, .95])
    room = warm * F32(white * np.clip(rng.uniform(.018, .030) / inner.mean(), .035, .10))          # somebody turned the lights down
    lamp, size = np.array([rng.choice([-1, 1]) * rng.uniform(40, 110), 175, rng.uniform(-30, 60)], F32), rng.uniform(9, 16)

    def around(o, d, rough=0):
        """Light from everything but the bowl and the desk."""
        dz = np.where(np.abs(d[..., 2]) < 1e-5, F32(-1e-5), d[..., 2])
        t = (F32(back) - o[..., 2]) / dz
        x, y = o[..., 0] + t * d[..., 0] - F32(cx), o[..., 1] + t * d[..., 1] - F32(cy)
        out = room * (F32(.30) + F32(.45) * np.clip(d[..., 1], 0, 1) + F32(.35) * np.clip(d[..., 0] * np.sign(lamp[0]), 0, 1))[..., None]
        if rough < 2:
            q = np.maximum(d[..., 1], .02)
            e = np.hypot(o[..., 0] + (175 - o[..., 1]) / q * d[..., 0] - lamp[0], o[..., 2] + (175 - o[..., 1]) / q * d[..., 2] - lamp[2])
            out = out + (room * 48) * smooth(-e, -size * (1.05 + rough), -size * (.95 - .6 * rough))[..., None]
        on = (t > 0) & (np.abs(x) < sw / 2 + 1) & (np.abs(y) < sh / 2 + 1)
        lit = on & (np.abs(x) < sw / 2) & (np.abs(y) < sh / 2)
        if rough:
            m, k = (soft if rough < 2 else softer), pw / sw / 4
            near = (t > 0) & (np.abs(x) < sw * .74) & (np.abs(y) < sh * .74)
            e = F32(.5 if rough < 2 else 2.4)
            veil = smooth(sw / 2 + 1 - np.abs(x), -e, e) * smooth(sh / 2 + 1 - np.abs(y), -e, e) * (t > 0)
            return out * (1 - veil)[..., None] + look(m, (x + sw * .75) * k, (y * -1 + sh * .75) * k) * near[..., None]
        return np.where(lit[..., None], look(tex, (x / sw + .5) * pw - .5, (.5 - y / sh) * ph - .5), np.where(on[..., None], room * .03, out))

    # light on every surface: a gather over the hemisphere, then three bounces
    na, wall_y, out_y = 64, np.linspace(.64, pot.H - .03, 22), np.linspace(.02, pot.H - .03, 18)
    desk_r = np.concatenate([np.linspace(.3, pot.rf, 4), pot.rf + np.geomspace(.08, 55, 34)])
    turns = np.arange(na) * 2 * np.pi / na
    ring = np.stack([np.cos(turns), np.zeros(na), np.sin(turns)], -1)
    P, N = [], []
    for y in wall_y:
        P.append(ring * pot.radius(0, y) + [0, y, 0])
        N.append(pot.normal(0, P[-1]))
    for y in out_y:
        P.append(ring * (pot.radius(1, y) if y > pot.foot else pot.rf) + [0, y, 0])
        N.append(pot.normal(1, P[-1]) if y > pot.foot else ring)
    for y in np.arange(9) * np.pi / 4:                  # the rim, round and round
        N.append(ring * math.cos(y) + [0, math.sin(y), 0])
        P.append(ring * pot.R + [0, pot.H, 0] + N[-1] * pot.lip)
    for r in desk_r:
        P.append(ring * r + [0, 0, 0])
        N.append(ring * 0 + [0, 1, 0])
    P, N = np.concatenate(P).astype(F32), np.concatenate(N).astype(F32)
    n, first, desk0 = 288, len(wall_y), len(wall_y) + len(out_y) + 9
    desk, dk = planks(rng)
    wide = desk[::16, ::16].mean((0, 1))
    tone = np.concatenate([np.broadcast_to(c, (m, 3)) for c, m in ((inner, first * na), (outer, len(out_y) * na), (lipc, 9 * na), (wide, len(desk_r) * na))])

    def cell(P, kind):
        """Where in the table of light a point is: ring (a real number), turn."""
        a = np.arctan2(P[..., 2], P[..., 0]) * F32(na / 2 / np.pi) % na
        y, r = P[..., 1], np.hypot(P[..., 0], P[..., 2])
        i = np.where(kind == 0, np.interp(y, wall_y, np.arange(first)), np.where(kind < 3, first + np.interp(y, out_y, np.arange(len(out_y))), desk0 + np.interp(r, desk_r, np.arange(len(desk_r)))))
        i = np.where(kind == 3, desk0 - 9 + np.arctan2(y - pot.H, r - pot.R) * (4 / np.pi) % 8, i)
        return i.astype(F32), a.astype(F32)

    def gather(part):
        P, N = part
        s = (np.arange(n) + .5) / n
        a = np.arange(n) * 2.399963 + rng_turn[:len(P), None]
        t = unit(np.cross(N, np.where(np.abs(N[:, 1:2]) > .9, [[1, 0, 0]], [[0, 1, 0]])))
        b = np.cross(N, t)
        d = (N[:, None] * np.sqrt(1 - s)[None, :, None] + (t[:, None] * np.cos(a)[..., None] + b[:, None] * np.sin(a)[..., None]) * np.sqrt(s)[None, :, None]).astype(F32)
        o = np.broadcast_to((P + .01 * N)[:, None], d.shape)
        t, kind = pot.hit(o, d, False)
        ground = (kind < 0) & (d[..., 1] < 0)
        t = np.where(ground, -o[..., 1] / np.minimum(d[..., 1], -1e-5), t)
        kind = np.where(ground, 4, kind)
        light = around(o, d, 2)
        light[kind >= 0] = 0
        i, a = cell(o + t[..., None] * d, kind)
        to = np.where(kind >= 0, np.round(i).astype(np.int32) * na + np.round(a).astype(np.int32) % na, -1)
        # the lamp
        q = np.sqrt((np.arange(24) + .5) / 24) * size
        L = lamp + np.stack([q * np.cos(np.arange(24) * 2.4), q * 0, q * np.sin(np.arange(24) * 2.4)], -1).astype(F32)
        l = L[None] - o[:, :24]
        far2 = dot(l, l)
        l = l / np.sqrt(far2)[..., None]
        seen = (pot.hit(o[:, :24], l, False)[1] < 0) * np.clip(dot(l, N[:, None]), 0, 1) * l[..., 1] / far2
        return light.mean(1) + room * 48 * F32(size * size) * seen.mean(1)[:, None], to
    rng_turn = rng.uniform(0, 6.28, 512)
    with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
        base, to = (np.concatenate(v) for v in zip(*pool.map(gather, [(P[i:i + 256], N[i:i + 256]) for i in range(0, len(P), 256)])))
        E = base
        for _ in range(3):
            E = base + np.where((to >= 0)[..., None], (E * tone)[to], 0).mean(1)
        E = E.reshape(-1, na, 3)
        for _ in range(2):
            E = .5 * E + .25 * np.roll(E, 1, 1) + .25 * np.roll(E, -1, 1)
        E = np.concatenate([E, E[:, :1]], 1).astype(F32)

        def lit(P, kind):
            i, a = cell(P, kind)
            return look(E, a, i)

        # desk and keyboard, as if there were no bowl
        caps, ck = keycaps()
        face, fk = keyboard(29.5, 11.6, .9, 1.9, False, (30, 30, 32), (52, 52, 56), (185, 185, 185))
        kx, kz = rng.uniform(-9, 9), -float(pot.radius(1, 2.)) - rng.uniform(.6, 1.6) - 11.6
        ka = math.radians(rng.uniform(-5, 5))
        cs, sn = F32(math.cos(ka)), F32(math.sin(ka))

        def on_keys(P):                                 # in the keyboard's own axes, from its far left corner
            x, z = P[..., 0] - F32(kx), P[..., 2] - F32(kz + 5.8)
            return x * cs + z * sn + F32(14.75), z * cs - x * sn + F32(5.8)

        def behind(rows):
            yy, xx = np.mgrid[rows:min(rows + 50, H), 0:W].astype(F32) + F32(.5)
            d = rays(xx, yy)
            t = -C[1] / np.minimum(d[..., 1], -.02)
            P = C + t[..., None] * d
            x, z = on_keys(P)
            under = np.maximum(box(x - 14.75, z - 5.8, 14.75, 5.8, .6), 0)
            light = lit(P, np.full(t.shape, 4))
            out = look(desk, (P[..., 0] + 37) * dk, (P[..., 2] + 42) * dk) * light * (1 - .8 * np.exp(-under / .8))[..., None]
            bare = np.ones(t.shape, F32)
            # the keyboard is felt for from its top down
            top = (F32(2.02) - C[1]) / np.minimum(d[..., 1], -.02)
            x, z = on_keys(C + top[..., None] * d)
            near = np.nonzero(box(x - 14.75, z - 5.8, 14.75, 5.8, 0) * 1 < 3.6)
            if near[0].size:
                d, lo, hi = d[near], top[near], t[near]
                step, at, done = (hi - lo) / 44, lo, np.zeros(lo.shape, bool)
                tall = lambda P: caps[np.clip(((P[2] + 2) * ck).astype(np.int32), 0, caps.shape[0] - 1), np.clip(((P[1] + 2) * ck).astype(np.int32), 0, caps.shape[1] - 1), 0]
                place = lambda t: (C[1] + t * d[:, 1],) + on_keys(C + t[:, None] * d)
                for _ in range(44):
                    p = place(at)
                    done |= p[0] < tall(p)
                    at = np.where(done, at, at + step)
                a, b = at - step, at
                for _ in range(5):
                    m = (a + b) / 2
                    p = place(m)
                    under = p[0] < tall(p)
                    a, b = np.where(under, a, m), np.where(under, m, b)
                y, x, z = place(b)
                u, v, e = (x + 2) * ck - .5, (z + 2) * ck - .5, 1.6
                gx, gz = ((look(caps, u + i, v + j) - look(caps, u - i, v - j))[:, 0] * ck / 2 / e for i, j in ((e, 0), (0, e)))
                n = unit(np.stack([-gx * cs + gz * sn, np.ones_like(gx), -gz * cs - gx * sn], -1))
                P = C + b[:, None] * d
                on = done & (y > .03)
                light = lit(P * np.array([1, 0, 1], F32), np.full(on.shape, 4))
                deep = smooth(y, .75, 1.9)
                n2 = unit(n + np.stack([.05 * np.sin(x * 3.3), 0 * x, .05 * np.cos(z * 3.3)], -1).astype(F32))
                gloss = around(P, mirrored(d, n2), 2) * (.45 * fresnel(-dot(d, n2), 1.5) * (.25 + .75 * deep) * (P[:, 1] > .5))[:, None]
                body = look(face, x * fk, z * fk) * light * ((.22 + .78 * deep) * (.30 + .70 * n[:, 1]))[:, None] + gloss
                out[near] = np.where(on[:, None], body, out[near])
                t[near], bare[near] = np.where(on, b, t[near]), ~on
            return out, t, bare
        ground, deep, bare = (np.concatenate(v) for v in zip(*pool.map(behind, range(0, H, 50))))

        # wood is no mirror, but it shines a little
        yy, xx = np.mgrid[5:H:10, 5:W:10].astype(F32)
        d = rays(xx, yy)
        P = C + (C[1] / np.maximum(-d[..., 1], .02))[..., None] * d
        x, z = on_keys(P)
        r = d * np.array([1, -1, 1], F32)
        shut = pot.hit(P, r, False)[1] >= 0
        sheen = np.where(shut[..., None], E[first + 8].mean(0) * outer, around(P, r, 2)) * (fresnel(-d[..., 1], 1.45) * .75 * (1 - np.exp(-np.maximum(box(x - 14.75, z - 5.8, 14.75, 5.8, .6), 0) / 1.5)))[..., None]
        sheen = blur(sheen, 6)
        sheen = scaled(sheen, W, H, Image.BILINEAR)
        ground += sheen * bare[..., None]

        # the bowl
        waves = [(rng.uniform(1.2, 4), rng.uniform(0, 6.28), rng.uniform(0, 6.28)) for _ in range(7)]
        calm = rng.uniform(.0003, .0009)
        spots = np.clip(blur(rng.standard_normal((900, 900), F32), 1.2) * 4 - 1.3, 0, 1)[..., None]
        cloud = (1 + .05 * noise(rng, 900, 900, 60) + .025 * noise(rng, 900, 900, 9))[..., None]

        def glaze(P, kind):
            r = np.hypot(P[..., 0], P[..., 2])
            a = (r + P[..., 1]) / np.maximum(r, .01) * 30
            u, v = P[..., 0] * a + 450, P[..., 2] * a + 450
            c = np.where((kind == 0)[..., None], inner, np.where((kind == 1)[..., None], outer, lipc)) * (1 - speck * look(spots, u, v)) * look(cloud, u, v)
            fade = smooth(P[..., 1], pot.H - .9, pot.H - .05) * .55         # glaze runs thin towards the rim
            c = np.where((kind < 2)[..., None], c * (1 - fade[..., None]) + lipc * fade[..., None], c)
            if line:
                y = pot.H - P[..., 1]
                ink = np.where(kind == 0, smooth(-np.abs(y - .7), -.09, -.05), np.maximum(smooth(-np.abs(y - .6), -.13, -.09), smooth(-np.abs(y - 1.0), -.05, -.02)))
                c = c * (1 - .85 * ink[..., None]) + np.array(line, F32) * .85 * ink[..., None]
            return c

        def crock(P, d, kind, deep=0):
            """Light coming from a point of the bowl."""
            n = np.where((kind == 0)[..., None], pot.normal(0, P), np.where((kind == 1)[..., None], pot.normal(1, P), P * np.array([1, 0, 1], F32) / np.hypot(P[..., 0], P[..., 2])[..., None]))
            q = np.stack([P[..., 0], P[..., 1] * 0, P[..., 2]], -1)
            n = np.where((kind == 3)[..., None], (P - np.array([0, pot.H, 0], F32) - q / np.hypot(P[..., 0], P[..., 2])[..., None] * F32(pot.R)) / F32(pot.lip), n).astype(F32)
            c = glaze(P, kind) * lit(P, kind)
            if deep:
                return c
            r = mirrored(d, n)
            t, k = pot.hit(P + n * F32(.01), r, False)
            hit = k >= 0
            Q = P + t[..., None] * r
            s = np.where((kind == 3)[..., None], around(P, r, 2), around(P, r, 1))
            low = ~hit & (r[..., 1] < 0)
            s = np.where(low[..., None], wide * lit(P - (P[..., 1] / np.minimum(r[..., 1], -1e-4))[..., None] * r, np.full(k.shape, 4)), s)
            s = np.where(hit[..., None], np.where((k == 0)[..., None], inner, outer) * lit(np.where(hit[..., None], Q, 1), k), s)
            return c + s * (fresnel(-dot(d, n), 1.5) * np.where(kind == 3, .4, .7))[..., None]

        def water(P, d):
            x, z, r = P[:, 0], P[:, 2], np.hypot(P[:, 0], P[:, 2])
            gx = sum(calm * np.cos(a) * np.sin((x * np.cos(a) + z * np.sin(a)) * 2 * np.pi / w + p) for w, a, p in waves)
            gz = sum(calm * np.sin(a) * np.sin((x * np.cos(a) + z * np.sin(a)) * 2 * np.pi / w + p) for w, a, p in waves)
            climb = .9 * np.exp(-(edge - r) / .05)                      # water creeps up the wall
            n = unit(np.stack([-gx - climb * x / r, np.ones_like(x), -gz - climb * z / r], -1).astype(F32))
            c = np.clip(-dot(d, n), .02, 1)
            m = mirrored(d, n)
            m[:, 1] = np.abs(m[:, 1])
            t, k = pot.hit(P, m)
            s = around(P, m)
            i = np.nonzero(k >= 0)
            s[i] = crock((P + t[:, None] * m)[i], m[i], k[i], 1)
            e = F32(1 / 1.333)
            b = e * d + (e * c - np.sqrt(1 - e * e * (1 - c * c)))[:, None] * n
            t, _ = pot.hit(P, b, False)
            Q = P + np.minimum(t, 30)[:, None] * b
            f = fresnel(c, 1.333)[:, None]
            return f * s + (1 - f) * .92 * crock(Q, b, np.zeros(len(P), np.int8), 1) * np.array([.96, 1, .98], F32) ** (t[:, None].clip(0, 20) * .5)

        def front(rows):
            yy, xx = np.mgrid[rows:min(rows + 40, H), 0:W].astype(F32)
            out, cover, count = np.zeros(xx.shape + (3,), F32), np.zeros(xx.shape, F32), np.full(xx.shape, 2, F32)
            todo, last = np.nonzero(xx >= 0), 0
            for i, (ox, oy) in enumerate(((.125, .375), (.625, .125), (.375, .875), (.875, .625))):
                if i == 2:                              # two rays do where the picture is smooth
                    rough = np.abs(out - 2 * last).max(2) > .08 * out.max(2)
                    rough |= cover == 1
                    rough = np.asarray(Image.fromarray(rough).convert("L").filter(ImageFilter.MaxFilter(3))) > 0
                    todo, count = np.nonzero(rough), count + 2 * rough
                d = rays(xx[todo] + F32(ox), yy[todo] + F32(oy))
                t, kind = pot.hit(C, d)
                w = (F32(level) - C[1]) / d[:, 1]
                P = C + w[:, None] * d
                wet = (np.hypot(P[:, 0], P[:, 2]) < edge) & (w < t)
                c = np.zeros(d.shape, F32)
                q = np.nonzero(wet)
                if q[0].size:
                    c[q] = water(P[q], d[q])
                q = np.nonzero((kind >= 0) & ~wet)
                if q[0].size:
                    c[q] = crock(C + t[q][:, None] * d[q], d[q], kind[q])
                out[todo] += c
                cover[todo] += (kind >= 0) | wet
                last = c.reshape(out.shape) if i == 0 else 0
            return out / count[..., None], cover / count
        body, cover = (np.concatenate(v) for v in zip(*pool.map(front, range(0, H, 40))))
        # out of focus behind
        focus = far + rng.uniform(0, 3)
        wide_ = F32(.30 / 4 * F / focus) * np.abs(deep - focus) / deep
        steps = [0, 1.2, 2.4, 4.8, 9.6]
        layers = [ground, *pool.map(lambda s: blur(ground, s), steps[1:])]
    out = np.zeros_like(ground)
    for i, q in enumerate(steps):
        lo, hi = steps[max(i - 1, 0)], steps[min(i + 1, 4)]
        up_ = np.clip((wide_ - lo) / max(q - lo, 1e-6), 0, 1) if i else 1
        out += layers[i] * (up_ * (1 - (np.clip((wide_ - q) / max(hi - q, 1e-6), 0, 1) if i < 4 else 0)))[..., None]
    out = out * (1 - cover[..., None]) + body
    bright = np.percentile(out[::6, ::6].max(2), 99)
    gain = min(.85 / bright, .25 / out[::6, ::6].mean())
    out = out * .95 + blur(out, 40) * .03 + blur(out, 200) * .02           # stray light in the lens
    return (out * gain).astype(F32)


# ---- the screen copied by hand onto a sheet of paper ----

def thin(mask):
    """Zhang and Suen: wear a shape down to lines one pixel wide. Only the pixels still there are looked at."""
    h, w = mask.shape[0] + 2, mask.shape[1] + 2
    m = np.zeros((h, w), np.uint8)
    m[1:-1, 1:-1] = mask
    m, ring = m.ravel(), np.array([-w, 1 - w, 1, 1 + w, w, w - 1, -1, -1 - w])
    live = np.flatnonzero(m)
    for turn_ in range(60):
        gone = 0
        for a, b in (((0, 2, 4), (2, 4, 6)), ((0, 2, 6), (0, 4, 6))):
            n = m[live[:, None] + ring]
            many, steps = n.sum(1), ((n == 0) & (np.roll(n, -1, 1) == 1)).sum(1)
            off = (many >= 2) & (many <= 6) & (steps == 1) & (n[:, a].min(1) == 0) & (n[:, b].min(1) == 0)
            m[live[off]] = 0
            live, gone = live[~off], gone + off.sum()
        if not gone:
            break
    return m.reshape(h, w)[1:-1, 1:-1]


def trace(lines, least=2):
    """Follow lines one pixel wide as a pen would, straight on where they cross. Returns arrays of (x, y)."""
    h, w = lines.shape
    todo = dict.fromkeys((np.flatnonzero(lines)).tolist())
    ring = [(d, dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy for d in (dy * w + dx,)]
    ends = [p for p in todo if sum(p + d in todo for d, _, _ in ring) == 1]
    out = []
    for p in ends + list(todo):
        if p not in todo:
            continue
        del todo[p]
        path, hx, hy = [p], 0., 0.
        while True:
            best, to = -9, None
            for d, dx, dy in ring:
                q = p + d
                if q in todo and 0 <= p % w + dx < w:
                    s = (dx * hx + dy * hy) / math.hypot(dx, dy) - .1 * math.hypot(dx, dy)
                    if s > best:
                        best, to, go = s, q, (dx, dy)
            if to is None:
                break
            p = to
            del todo[p]
            path.append(p)
            hx, hy = .75 * hx + .25 * go[0], .75 * hy + .25 * go[1]
        if len(path) >= least:
            path = np.array(path)
            out.append(np.stack([path % w, path // w], 1).astype(float))
    return out


def islands(mask):
    """Connected parts of a small mask: numbers from 1, and how many."""
    lab, up, last = np.zeros(mask.shape, np.int32), [0], []

    def root(i):
        while up[i] != i:
            up[i] = i = up[up[i]]
        return i
    for y, row in enumerate(np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)):
        now = []
        for a, b in zip(np.flatnonzero(row == 1).tolist(), np.flatnonzero(row == -1).tolist()):
            on = [root(i) for p, q, i in last if p <= b and q >= a]
            i = min(on) if on else len(up)
            if not on:
                up.append(i)
            for j in on:
                up[j] = i
            now.append((a, b, i))
            lab[y, a:b] = i
        last = now
    names = np.array([root(i) for i in range(len(up))])
    _, names = np.unique(names, return_inverse=True)
    return names[lab], int(names.max()) if len(up) > 1 else 0


def corners(p, slack):
    """Douglas and Peucker: the points that matter."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        far = np.hypot(*d)
        q = p[a + 1:b] - p[a]
        off = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / far if far > 1e-6 else np.hypot(q[:, 0], q[:, 1])
        i = int(off.argmax())
        if off[i] > slack:
            keep.add(a + 1 + i)
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return sorted(keep)


def even(p, step):
    """The same line with points that far apart."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, i]) for i in (0, 1)], 1)


def calmed(p, s):
    """A line with its small bends taken out; the ends stay."""
    r = int(min(3 * s, len(p) - 1))
    if r < 1:
        return p
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * s * s))
    q = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return np.stack([np.convolve(q[:, i], g / g.sum(), "valid") for i in (0, 1)], 1)


def copied(image, rng, PW, PH):
    """What the pen leaves on a sheet of PW x PH: 0 nothing, 1 full ink."""
    iw, ih = image.size
    k = min(2200 / max(iw, ih), 6)
    w, h = max(16, round(iw * k)), max(16, round(ih * k))
    a = np.asarray(image.resize((w, h), Image.BICUBIC if k > 1 else Image.LANCZOS), F32) / 255
    small = image.resize((max(8, w // 4), max(8, h // 4)), Image.BOX)
    base, more = (small.filter(ImageFilter.MedianFilter(i)) for i in (9, 25))       # the same without anything thin; where that leaves scraps of big letters, less still
    m = blur(np.abs(np.asarray(small, F32) - np.asarray(base, F32)).max(2), 4)
    calm = np.ptp(np.stack([np.asarray(more.filter(f(9)), F32) for f in (ImageFilter.MinFilter, ImageFilter.MaxFilter)]), 0).max(2) < 14        # letters stand on plain ground
    base = Image.composite(more, base, Image.fromarray((smooth(m, 7, 16) * calm * 255).astype(np.uint8)))
    ground, wide = np.asarray(base, F32), lambda im: np.asarray(im.resize((w, h), Image.BILINEAR), F32) / 255
    over = np.maximum(wide(base.filter(ImageFilter.MinFilter(5))) - a, a - wide(base.filter(ImageFilter.MaxFilter(5)))).max(2)
    over = np.maximum(over + 1.3 * (over - blur(over, max(1.2 * k, 1))), 0)      # small print has run together
    peak = Image.fromarray((np.clip(over, 0, 1) * 255).astype(np.uint8)).resize(small.size, Image.BILINEAR).filter(ImageFilter.MaxFilter(5))
    peak = np.asarray(peak.resize((w, h), Image.BILINEAR), F32) / 255
    # photographs have hardly a flat spot
    g = np.asarray(small.convert("L"), F32)
    busy = np.maximum(np.abs(np.diff(g, axis=0, prepend=g[:1])), np.abs(np.diff(g, axis=1, prepend=g[:, :1]))) > .5
    photo = smooth(blur(busy.astype(F32), 7), .35, .6)
    photo_ = np.asarray(Image.fromarray(photo).resize((w, h), Image.BILINEAR))
    mask = (over > .055 + .22 * photo_) & (over > .5 * peak) & (over >= np.percentile(over[::4, ::4], 86))         # more than that nobody copies
    # what hangs together is a line of text, or a rule, or an icon
    cell = np.asarray(Image.fromarray(mask).convert("L").resize(small.size, Image.BOX)) > 20
    cell = np.asarray(Image.fromarray(cell).convert("L").filter(ImageFilter.MaxFilter(3))) > 0
    joined = cell.copy()
    for i in range(1, 4):
        joined[:, i:] |= cell[:, :-i]
        joined[:, :-i] |= cell[:, i:]
    lab, n = islands(joined)
    fit = min(PW * rng.uniform(.90, .95) / w, PH * rng.uniform(.90, .95) / h)
    ox, oy = (PW - w * fit) * rng.uniform(.35, .65), (PH - h * fit) * rng.uniform(.35, .65)
    sway = [[(rng.uniform(5, 13), rng.uniform(.6, 1.7) * 2 * np.pi / PW, rng.uniform(.6, 1.7) * 2 * np.pi / PH, rng.uniform(0, 6.28)) for _ in range(3)] for _ in (0, 1)]

    def place(p):
        """From the screen to the paper, by eye."""
        p = np.stack([ox + p[:, 0] * fit, oy + p[:, 1] * fit], 1)
        return p + np.stack([sum(s * np.sin(p[:, 0] * u + p[:, 1] * v + f) for s, u, v, f in part) for part in sway], 1)
    big = 3
    ink = Image.new("L", (PW * big, PH * big))
    pen = ImageDraw.Draw(ink)
    nib = rng.uniform(3.1, 3.9)

    def stroke(p, size=1., press=1.):
        """One go of the pen along points on the paper."""
        p = even(p, 1.2)
        n = len(p)
        t = np.linspace(0, 1, n)
        force = press * rng.uniform(.82, 1.08) * (1 + .10 * np.sin(t * rng.uniform(2, 9) + rng.uniform(0, 6)))
        force = force * (1 - rng.uniform(.0, .35) * np.exp(-t * n / 12)) * (1 - rng.uniform(.2, .6) * np.exp(-(1 - t) * n / 16))    # lands, and is flicked away
        r, v = nib * size * (.55 + .45 * force) * big / 2, np.minimum(255, 70 + 180 * force).astype(int).tolist()
        for x0, y0, x1, y1, f in zip(*(p * big - r[:, None]).T.tolist(), *(p * big + r[:, None]).T.tolist(), v):
            pen.ellipse((x0, y0, x1, y1), f)

    def shaky(p, much):
        n = len(p)
        m = max(2, n // 9 + 2)
        return p + much * np.stack([np.interp(np.linspace(0, m - 1, n), np.arange(m), rng.standard_normal(m)) for _ in (0, 1)], 1)

    def draw(p, size=1., press=1.):
        """A contour, side by side and arc by arc; p in pixels of the paper."""
        p = even(p, 4)
        if len(p) < 4:
            return stroke(p, size, press)
        c = corners(p, 7)
        cut = [0]
        for a, b, d in zip(c, c[1:], c[2:]):
            u, v = p[b] - p[a], p[d] - p[b]
            if u @ v < .62 * np.hypot(*u) * np.hypot(*v) and min(np.hypot(*u), np.hypot(*v)) > 16:
                cut.append(b)
        for a, b in zip(cut, cut[1:] + [len(p) - 1]):
            q = p[a:b + 1]
            if len(q) < 3:
                continue
            chord, run = np.hypot(*(q[-1] - q[0])), 4 * (len(q) - 1)
            if chord > .975 * run and run > 24:                         # meant to be straight: one quick line, a bit past its ends
                d = (q[-1] - q[0]) / chord
                past = rng.uniform(-3, 12, 2) * min(1, run / 150)
                e = np.stack([q[0] - d * past[0], q[-1] + d * past[1]]) + rng.normal(0, 1.6 + .002 * run, (2, 2))
                t = np.linspace(0, 1, max(3, int(run / 8)))[:, None]
                q = e[0] + (e[1] - e[0]) * t + np.array([-d[1], d[0]]) * 4 * t * (1 - t) * rng.normal(0, .006) * run
                q = shaky(q, .9)
            else:
                q = shaky(calmed(q, 3.2), .8)
            while True:                                                 # long ones take several goes
                go = int(rng.uniform(90, 230) / (chord / max(len(q) - 1, 1) + 1e-6)) if chord > 1 else len(q)
                go = max(go, 12)
                if len(q) < 1.5 * go:
                    stroke(q, size, press)
                    break
                stroke(q[:go], size, press)
                q = q[go - int(rng.integers(1, 4)):] + rng.normal(0, 1.3, 2)
    # thin things: writing and rules
    paths = trace(thin(mask), 1)
    solid = np.asarray(Image.fromarray(mask).convert("L").filter(ImageFilter.MinFilter(11))) > 0
    groups = {}
    for p in paths:
        x, y = p[len(p) // 2].astype(int)
        groups.setdefault(int(lab[min(y // 4, lab.shape[0] - 1), min(x // 4, lab.shape[1] - 1)]), []).append(p)
    boxes = {}
    for g, ps in groups.items():
        q = np.concatenate(ps)
        boxes[g] = (*q.min(0), *q.max(0))
    text = {g: b for g, b in boxes.items() if g and 5 < b[3] - b[1] < 90 and sum(map(len, groups[g])) > .8 * (b[2] - b[0] + b[3] - b[1]) and len(groups[g]) > 1}
    for g, ps in groups.items():
        x0, y0, x1, y1 = boxes[g]
        if g not in text:
            lines = max(map(len, ps)) > 40
            for p in ps:
                if len(p) > 14:
                    draw(place(calmed(p, 2)))
                    continue
                if lines:                              # a crumb where two thick lines meet
                    continue
                x, y = p.mean(0)
                r = 1.15 * math.sqrt(mask[max(0, int(y) - 14):int(y) + 14, max(0, int(x) - 14):int(x) + 14].sum() / math.pi)
                if solid[int(y), int(x)]:                               # a blob, filled in round and round
                    t = np.linspace(0, 1, 40)
                    stroke(place(np.stack([x + r * t * np.cos(19 * t), y + r * t * np.sin(19 * t)], 1)), 1, 1.1)
            continue
        # written larger than it was, if there is room
        room = 1.5
        for o, (a0, b0, a1, b1) in text.items():
            if o != g and a0 < x1 and a1 > x0 and b1 - b0 > .5 * (y1 - y0):
                room = min(room, .94 * abs((b0 + b1) - (y0 + y1)) / (y1 - y0 + b1 - b0 + 1e-6) * 2)
            if o != g and b0 < y1 and b1 > y0 and a0 >= x1:
                room = min(room, .97 * (a0 - x0) / (x1 - x0 + 1))
        last = x1 > .85 * w                             # what stands at the right edge grows to the left
        row = ground[min(int(y0 + y1) // 8, len(ground) - 1)]           # and it stays in its box
        row = row[:int(x0) // 4 + 1][::-1] if last else row[int(x1) // 4:]
        edge = np.flatnonzero(np.abs(row - row[min(1, len(row) - 1)]).max(1) > 5)
        if len(edge):
            room = min(room, 1 + .3 * max(0, 4 * edge[0] - 6) / (x1 - x0 + 1))
        room = max(1., min(room, 1.4 if last else .99 * (w - x0) / (x1 - x0 + 1)))
        high = (y1 - y0) * fit * room
        mid, tilt, slant = np.array([[x1 if last else x0, (y0 + y1) / 2]]), rng.normal(0, .007), rng.normal(.06, .06)
        at = place(mid)[0] + rng.normal(0, 1.3, 2)
        size = float(np.clip(high / 60, .62, 1.))
        jump, seed = rng.uniform(.02, .05) * high, rng.uniform(0, 6.28, 2)
        if high < 15:                                                   # too small to bother: a scrawl
            x, end = 0, (x1 - x0) * fit * room
            while x < end:
                long = min(rng.uniform(1.5, 6) * high, end - x)
                n = max(4, int(long / high * 5))
                q = np.stack([x + np.linspace(0, long, n) + rng.normal(0, .06, n) * high, np.where(np.arange(n) % 2, .32, -.32) * high * rng.uniform(.4, 1.1, n)], 1)
                stroke(at - [end * last, 0] + calmed(even(q, 2), 1.2), .6, .9)
                x += long + .6 * high
            continue
        near = np.concatenate(ps)
        for p in ps:
            if len(p) < 3:                              # a dot, or only a crumb of something else
                if mask[max(0, int(p[0, 1]) - 3):int(p[0, 1]) + 4, max(0, int(p[0, 0]) - 3):int(p[0, 0]) + 4].sum() < 8 or (np.abs(near - p[0]).max(1) < 7).sum() > len(p):
                    continue
                p = p[:1] + [[0, 0], [1.5, 2.5]]
            q = (calmed(p, 1.3) - mid) * fit * room
            q = q + rng.normal(0, .022 * high, 2)
            q[:, 1] += jump * (np.sin(q[0, 0] / high * 1.1 + seed[0]) + .6 * np.sin(q[0, 0] / high * 2.7 + seed[1])) + tilt * q[:, 0]
            q[:, 0] -= slant * q[:, 1]
            if len(q) > 5:
                q = shaky(q, .010 * high)
            stroke(at + q, size, 1.05)
    # solid things: outlines
    half = (max(8, w // 2), max(8, h // 2))
    hole = np.asarray(Image.fromarray(mask).convert("L").filter(ImageFilter.MaxFilter(7)).resize(half, Image.BILINEAR), F32)[..., None] / 255
    b = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize(half, Image.BOX), F32) * (1 - hole) + np.asarray(base.resize(half, Image.BILINEAR), F32) * hole
    b = blur(b, 1.7)
    gy, gx = np.gradient(b, axis=(0, 1))
    i = np.abs(gx).sum(2) + np.abs(gy).sum(2)
    c = (np.abs(gx) + np.abs(gy)).argmax(2)[..., None]
    gx, gy = np.take_along_axis(gx, c, 2)[..., 0], np.take_along_axis(gy, c, 2)[..., 0]
    m = np.hypot(gx, gy)
    yy, xx = np.mgrid[0:half[1], 0:half[0]].astype(F32)
    ux, uy = gx / (m + 1e-6), gy / (m + 1e-6)
    side = [look(m[..., None], xx + s * ux, yy + s * uy)[..., 0] for s in (-1, 1)]
    ph = np.asarray(Image.fromarray(photo).resize(half, Image.BILINEAR))
    edge = (m >= side[0]) & (m > side[1]) & (m > .8 + 1.6 * ph) & ((hole[..., 0] < .3) | (ph > .5))
    for x0, y0, x1, y1 in text.values():                # writing has been seen to
        edge[max(0, int(y0 / h * half[1]) - 3):int(y1 / h * half[1]) + 4, max(0, int(x0 / w * half[0]) - 3):int(x1 / w * half[0]) + 4] = False
    for p in trace(thin(edge), 8):
        i = p.astype(int)
        strong, inside = m[i[:, 1], i[:, 0]].mean(), ph[i[:, 1], i[:, 0]].mean()
        if len(p) * strong > 60 + 160 * inside and len(p) > 10 + 14 * inside:
            draw(place(p * [w / half[0], h / half[1]]), 1.1 if inside > .5 else 1., 1.)
    # shade what is dark or coloured with a few slanting lines
    s = np.asarray(base, F32) / 255
    ground = np.median(s.reshape(-1, 3), 0)
    light = s @ np.array([.3, .59, .11], F32)
    for want, gap, most in ((np.where(photo > .3, light < min(.42, ground @ np.array([.3, .59, .11]) - .2), np.abs(s - ground).max(2) > .30), 11, .012), ((photo > .3) & (light < min(.60, ground @ np.array([.3, .59, .11]) - .2)) & (light >= .42), 22, .03)):
        for x0, y0, x1, y1 in text.values():
            want[max(0, int(y0 / 4) - 1):int(y1 / 4) + 2, max(0, int(x0 / 4) - 1):int(x1 / 4) + 2] = False
        spots, n = islands(want)
        count = np.bincount(spots.ravel(), minlength=n + 1)
        for g in np.argsort(-count[1:])[:40] + 1:
            if not 10 < count[g] < most * spots.size:
                continue
            ys, xs = np.nonzero(spots == g)
            way = math.radians(rng.uniform(48, 62))
            along, across = np.array([math.cos(way), -math.sin(way)]), np.array([math.sin(way), math.cos(way)])
            q = np.stack([xs, ys], 1) * 4.
            u, v, step = q @ along, q @ across, gap / fit
            for r in np.arange(v.min() + step * .4, v.max(), step):
                near = u[np.abs(v - r) < 3]
                if near.size < 2:
                    continue
                near = np.sort(near)
                for run in np.split(near, np.flatnonzero(np.diff(near) > 9) + 1):
                    if run[-1] - run[0] > 7:
                        e = place(np.stack([along * run[0] + across * r, along * run[-1] + across * r])) + rng.normal(0, 2, (2, 2))
                        stroke(e, .8, .85)
    return np.asarray(ink.resize((PW, PH), Image.BOX), F32) / 255


def sketch(image, rng):
    """The screen drawn by hand on a sheet that was folded up, photographed on the desk. Linear light out."""
    tall = image.height > image.width * 1.1
    k, (pw, ph) = 2480 / 29.7, ((21., 29.7) if tall else (29.7, 21.))    # an A4 sheet, in centimetres
    W, H = (1500, 2000) if tall else (2000, 1500)
    ink = copied(image.convert("RGB"), rng, round(pw * k), round(ph * k))[..., None]
    # the camera, over the sheet and not quite straight
    F, a = .80 * max(W, H), math.radians(rng.uniform(-4.5, 4.5))
    R = turn("y", rng.uniform(-7, 7)) @ turn("x", rng.uniform(1, 11))
    right, down, ahead = (R @ np.array(v) for v in ([math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.]))
    aim = np.array([rng.uniform(-.8, .8), rng.uniform(-.8, .8), 0]) + rng.choice([0, .9]) * np.array([rng.choice([-1, 1]), rng.choice([-1, 1]), 0])
    C = aim - ahead * F * max(pw / W, ph / H) * rng.uniform(.93, 1.06)
    # folds: where they are, how sharp, and which way each stretch of them goes
    folds = []
    for ax, (size, other) in enumerate(((pw, ph), (ph, pw))):
        at = [np.array([.25, .5, .75]), np.array([.335, .665])][rng.integers(2)] if (size > other) else [np.array([.5, .75]), np.array([.335, .665]), np.array([.25, .5, .75])][rng.integers(3)]
        for q in at:
            folds.append((ax, (q - .5) * size + rng.normal(0, .12), rng.normal(0, .006), rng.uniform(.05, .15) * rng.choice([-1, 1], 8, p=[.3, .7]) * rng.uniform(.5, 1.1, 8), rng.uniform(2, 4.5), rng.uniform(0, 6.28)))
    tooth = 1 + .012 * noise(rng, 1024, 1024, 2) + .010 * noise(rng, 1024, 1024, 24)
    sun, low = rng.uniform(0, 2 * np.pi), rng.uniform(.8, 1.35)           # from where the light comes, and how much from the side
    lx, ly = math.cos(sun), math.sin(sun)
    warm = pick(rng, [1.07, 1, .86], [1.04, 1, .92], [1.0, .97, 1.03], [1.10, 1, .80])
    white, blot = np.array([.80, .79, .765], F32), pick(rng, [.016, .016, .020], [.020, .040, .20], [.020, .026, .070])
    desk, dk = planks(rng)
    # the shadow of who takes the picture: a phone, and the arm that holds it
    side, sx, sy = rng.choice([-1, 1]), rng.uniform(.12, .42) * pw, rng.uniform(.10, .45) * ph
    lean, veil, soft = rng.uniform(-.5, .5), rng.uniform(.30, .55), rng.uniform(1.1, 2.4)

    def part(rows):
        yy, xx = np.mgrid[rows:min(rows + 100, H), 0:W].astype(F32) + F32(.5)
        d = [F32(ahead[i]) + (xx - W / 2) * F32(right[i] / F) + (yy - H / 2) * F32(down[i] / F) for i in range(3)]
        x, y = F32(C[0]) - F32(C[2]) / d[2] * d[0], F32(C[1]) - F32(C[2]) / d[2] * d[1]
        gx, gy, worn = (np.zeros_like(x) for _ in range(3))
        for ax, at, skew, tilt, reach, f in folds:
            p, q = (x, y) if ax == 0 else (y, x)
            u = p - F32(at) - F32(skew) * q - F32(.025) * np.sin(q * 1.7 + F32(f)) - F32(.012) * np.sin(q * 6.1 + F32(f))
            t = np.interp(q, np.linspace(-15, 15, 8 * 6), np.repeat(tilt, 6)).astype(F32)
            far = np.abs(u) / F32(reach)
            g = t * np.tanh(u / F32(.05)) * np.exp(-far) * (1 - F32(.6) * far)
            gx, gy = (gx + g, gy) if ax == 0 else (gx, gy + g)
            worn += np.sign(t) * np.exp(-(u / F32(.035)) ** 2)
        # light: a lamp or a window to one side, and what the room gives back
        near = 1 + F32(.36) * np.tanh((x * lx + y * ly) / 13)
        mx, my = (x - side * sx) * math.cos(lean) + (y - sy) * math.sin(lean), (y - sy) * math.cos(lean) - (x - side * sx) * math.sin(lean)
        dark = 1 - (1 - veil * smooth(-box(mx, my, 3.9, 7.8, 1.2), -soft, soft)) * (1 - .8 * veil * smooth(-box(mx - side * (3.2 + .12 * np.maximum(my, 0)), my - 13, 3.4, 11, 3), -1.4 * soft, 1.4 * soft))
        sunny = near * (1 - dark)
        light = .30 * (1 + .10 * x * lx / 15) + .70 * sunny * np.clip(1 + low * (gx * lx + gy * ly), .2, 1.6)
        light = light[..., None] * warm ** (.6 + .7 * sunny)[..., None]
        i = look(ink, (x / pw + .5) * ink.shape[1] - .5, (y / ph + .5) * ink.shape[0] - .5)
        grain = look(tooth[..., None], (x * 31) % 1022, (y * 31) % 1022)
        i = np.clip(i * (1 + 9 * (grain - 1)) * (1 - .35 * (np.abs(worn) > .5)[..., None]), 0, 1)
        sheet = (white * (1 + .05 * worn)[..., None] * grain * (1 - i) + blot * i) * light
        # the desk, and the shade of the sheet on it
        edge = box(x + .03 * np.sin(y * .9), y + .03 * np.sin(x * .7), pw / 2, ph / 2, .03)
        gap = np.maximum(box(x + .22 * lx, y + .22 * ly, pw / 2, ph / 2, .2), 0)
        table = look(desk, (x + 37) * dk, (y + 31) * dk) * (.30 + .70 * sunny * (1 - .75 * np.exp(-(gap / .28) ** 1.5)))[..., None] * warm * .8
        on = np.clip(.5 - edge * F / abs(C[2]), 0, 1)[..., None]
        return sheet * on + table * (1 - on)
    with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
        out = np.concatenate(list(pool.map(part, range(0, H, 100))))
    out = blur(out, .6)
    return (out * (.70 / np.percentile(out[::8, ::8].max(2), 90))).astype(F32)


# ---- a hand ----

def scaled(im, w, h, how=Image.BICUBIC):
    return np.stack([np.asarray(Image.fromarray(im[..., i]).resize((w, h), how)) for i in range(im.shape[2])], 2)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * F32(.25)


def unit3(a):
    return a / np.sqrt((a * a).sum(0) + F32(1e-12))


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class Hand:
    """A right hand pointing, in centimetres: wrist at the origin, x to the little finger, y to the fingertips, z out of the back."""

    K = 24

    def __init__(self, rng):
        j = lambda v: v * rng.uniform(.9, 1.1)

        def chain(root, side, sizes, bends, fat):
            p, a, out = np.array(root, float), 0, [np.array(root, float)]
            for n, b in zip(sizes, bends):
                a += math.radians(b)
                p = p + n * np.array([side * math.cos(a), math.cos(a), -math.sin(a)]) / math.hypot(1, side * math.cos(a))
                out.append(p)
            return np.array(out), fat
        c = rng.uniform(-6, 6)
        self.fingers = [chain((-2.5, 9.0, -.10), -.05, (4.5, 2.7, 1.8), (j(4), j(11), j(9)), (1.06, .88, .78, .66)),
                        chain((-.45, 9.4, .12), .02, (4.6, 2.9, 1.7), (60 + c, 104, 45), (.98, .94, .84, .68)),
                        chain((1.5, 8.85, -.08), .05, (4.2, 2.7, 1.7), (66 + c, 102, 45), (.94, .88, .78, .64)),
                        chain((3.0, 7.8, -.50), .10, (3.4, 2.0, 1.5), (64 + c, 100, 45), (.84, .76, .66, .56)),
                        (np.array([[-1.9, 1.6, -.9], [-4.0, 5.2, -2.0], [-3.9, 7.9, -2.9], [-2.5, 9.6, -3.4]]), (1.35, 1.18, 1.04, .80))]
        self.palm = [((-1.0, .4, -.1), (-2.45, 8.8, -.35), 1.45, 1.15), ((-.3, .4, .0), (-.45, 9.1, -.10), 1.5, 1.2), ((.5, .4, .0), (1.45, 8.6, -.25), 1.5, 1.12), ((1.2, .5, -.2), (2.95, 7.6, -.65), 1.4, 1.02),
                     ((1.6, 1.2, -1.2), (2.6, 6.4, -1.7), 1.5, 1.3), ((-1.2, 1.8, -1.2), (-2.2, 6.6, -1.8), 1.5, 1.3),
                     ((-1.15, .8, -.2), (-1.7, -26, 0), 1.62, 3.0), ((1.15, .8, -.2), (1.9, -26, 0), 1.62, 3.2)]
        self.ulna = (2.05, -1.3, .60)
        ends = [c for c in self.palm] + [(p[n], p[n + 1], f[n], f[n + 1]) for p, f in self.fingers for n in range(3)]
        self.a, self.b, self.r = (np.array([f(c) for c in ends]) for f in (lambda c: c[0], lambda c: c[1], lambda c: c[2:]))
        n = [noise(rng, 1100, 440, max(1, int(self.K / f))) for f in (.55, 1.7, 3.1, 8, 24, 12)]
        self.table = np.stack([.35 * n[0] + .25 * n[1], n[1], .008 * n[2] + .0032 * n[3] + .0016 * n[4], .05 * n[0] + .035 * n[1] + .02 * n[5]], 2).astype(F32)

    @staticmethod
    def cone(p, a, b, r0, r1):
        x, y, z = p[0] - F32(a[0]), p[1] - F32(a[1]), p[2] - F32(a[2])
        u, v, w = (F32(q - o) for o, q in zip(a, b))
        t = np.clip((x * u + y * v + z * w) / (u * u + v * v + w * w), 0, 1)
        x, y, z = x - t * u, y - t * v, z - t * w
        return np.sqrt(x * x + y * y + z * z) - (r0 + (r1 - r0) * t), t

    def __call__(self, p, which=False):
        """Distance to the skin; with which also the nearest finger (5: none) and how much it stands out."""
        c = np.array([float(v.mean()) for v in p])                # leave out what is too far off to matter
        far = math.sqrt(float(max(((p[0] - F32(c[0])) ** 2 + (p[1] - F32(c[1])) ** 2 + (p[2] - F32(c[2])) ** 2).max(), 0)))
        u = self.b - self.a
        t = np.clip(((c - self.a) * u).sum(1) / (u * u).sum(1), 0, 1)
        at = np.linalg.norm(c - self.a - t[:, None] * u, axis=1) - self.r[:, 0] - (self.r[:, 1] - self.r[:, 0]) * t
        m, d = len(self.palm), None
        top = at[:m].min() + 2 * far + 1.2
        for i in np.nonzero(at[:m] < top)[0]:
            a, b, r0, r1 = self.palm[i]
            q, _ = self.cone(p, a, b, F32(r0), F32(r1))
            d = q if d is None else smin(d, q, F32(1.1))
        if np.linalg.norm(c - self.ulna) - .85 < top:
            x, y, z = (p[i] - F32(self.ulna[i]) for i in range(3))
            d = smin(d, np.sqrt(x * x + y * y + z * z) - F32(.85), F32(.9))
        palm = best = d
        name, out, top = np.full(palm.shape, 5, np.int8), np.zeros_like(palm), at.min() + 2 * far + 1.6
        for i, (pts, fat) in enumerate(self.fingers):
            if at[m + 3 * i:m + 3 * i + 3].min() > top:
                continue
            f = None
            for n in range(3):
                q, t = self.cone(p, pts[n], pts[n + 1], F32(fat[n]), F32(fat[n + 1]))
                f = q if f is None else smin(f, q, F32(.25))
            if which:
                near = f < np.minimum(best, palm + F32(.25))
                name, best, out = np.where(near, np.int8(i), name), np.where(near, f, best), np.where(near, smooth(palm - f, 0, .7), out)
            d = np.minimum(d, smin(palm, f, F32(1.4 if i == 4 else 1.1)))
        return (d, name, out) if which else d

    def skin(self, p, n, name, out):
        """Fine relief in cm, colour, and how much of a nail it is."""
        red, mid, relief, tint = look(self.table, (p[0] + 9) * F32(self.K), (p[1] - p[2] + 28) * F32(self.K)).T       # laid over the knuckles
        x, y = p[0], p[1]
        # sinews and veins on the back of the hand
        back = np.clip(n[2], 0, 1) * np.where(name == 5, 1, 1 - out)
        for (rx, ry), a in zip(((-2.5, 9), (-.45, 9.4), (1.5, 8.85), (3.05, 7.8)), (1, .8, .6, .4)):
            way = x - (.35 * rx + .65 * rx * np.clip(y / ry, 0, 1) ** 1.2)
            relief = relief + .045 * a * back * np.exp(-(way / .24) ** 2) * smooth(y, 2.5, 5.5) * (1 - smooth(y, ry - 2, ry))
        vein = 0
        for x0, x1, y0, y1, w in ((2.4, .9, 8, 2.5, .5), (.5, 1.3, 7.8, 2.6, .8), (-1.4, .9, 7.4, 2.2, .7), (1.1, .2, 2.6, -14, .9), (-1.0, -1.7, 3, -14, .5)):
            t = np.clip((y - y0) / (y1 - y0), 0, 1)
            way = x - (x0 + (x1 - x0) * t) - .28 * np.sin(y * 1.3 + x0 * 5) - .22 * np.sin(y * 2.3 + x1 * 9)
            vein = vein + w * np.exp(-(way / .17) ** 2) * smooth(t, 0, .08) * (1 - smooth(t, .92, 1))
        vein = vein * back
        relief = relief + .022 * vein
        nail, plate = np.zeros_like(x), 0
        for i, (pts, fat) in enumerate(self.fingers[:4]):
            if not (name == i).any():
                continue
            on = (name == i) * out
            for b in range(3):
                axis = pts[b + 1] - pts[b]
                size = np.linalg.norm(axis)
                axis = (axis / size).astype(F32)
                up = np.array([0, -axis[2], axis[1]], F32)
                up /= np.linalg.norm(up)
                side = np.cross(axis, up)
                q = [p[k] - F32(pts[b][k]) for k in range(3)]
                s, lat, top = dot3(q, axis), dot3(q, side), smooth(dot3(n, up), .05, .7)
                if b and not i:                            # wrinkles over the two joints
                    for k in range(-3, 4):
                        c = k * (.135 if b == 1 else .10) + .02 * math.sin(k * 7.)
                        w = s - c * (1 - .55 * (lat / .8) ** 2) - .05 * np.sin(lat * 5 + k * 2.1) - .03 * mid
                        relief = relief - on * top * (.027 if b == 1 else .018) * (1 - .22 * abs(k)) * np.exp(-(w / .040) ** 2) * np.exp(-(lat / .55) ** 4)
                    red = red + on * top * .55 * np.exp(-(s / .5) ** 2)
                if b == 0:
                    red = red + on * top * .5 * np.exp(-((s - .1) / .7) ** 2)
                if b == 2:
                    red = red + on * .9 * smooth(s, .5, 1.9)
                    if not i:                              # the nail
                        a, w = (s - 1.40) / .70, lat / .47
                        e = (np.abs(a) ** 3.2 + np.abs(w) ** 3.2) ** (1 / 3.2)
                        nail = on * top * (1 - smooth(e, .95, 1.04))
                        relief = relief - on * top * .030 * np.exp(-((e - 1.04) / .07) ** 2) + nail * .012
                        end, moon = smooth(a, .72, .84), .16 * smooth(-a - .35 * w * w, .45, .62)
                        pink = np.array([.70, .42, .345], F32)[:, None] * (self.tone / self.tone.max()) ** .3
                        plate = pink + (np.array([.80, .72, .62], F32)[:, None] - pink) * np.clip(end + moon, 0, 1)

        tone = self.tone * (1 + tint)[None]
        tone = tone * np.exp(-np.clip(red, -.6, 1.6) * np.array([.05, .20, .21], F32)[:, None])
        tone = tone * (1 - vein * np.array([.10, .04, .01], F32)[:, None])
        return relief, tone * (1 - nail) + plate * nail, nail


def point_at(picture, rng):
    """Something worth pointing at, as fractions of the width and height. picture: linear, best the clean screenshot."""
    f = max(1, min(picture.shape[1] // 240, picture.shape[0]))
    h, w = picture.shape[0] // f, picture.shape[1] // f
    a = picture[:h * f, :w * f].mean(2).reshape(h, f, w, f).mean((1, 3)) ** .5
    a = blur(np.abs(a - blur(a, 3.)), 2.5)
    y, x = np.mgrid[0:h, 0:w].astype(F32)
    x, y = (x + .5) / w, (y + .5) / h
    a = np.where((np.abs(x - .48) < .40) & (np.abs(y - .44) < .34), (a / (a.mean() + 1e-6) * np.exp(-((x - .48) / .38) ** 2 - ((y - .44) / .32) ** 2)) ** 3 + 1e-6, 0).ravel()
    i = rng.choice(a.size, p=a.astype(np.float64) / a.sum(dtype=np.float64))
    return float(x.flat[i]), float(y.flat[i])


def finger(light, rng, target, glow, room, cm, left):
    """A hand reaches in and points at target (pixels). glow: mean light of the screen, room: light of the room, cm: pixels to a centimetre."""
    H, W = light.shape[:2]
    cm = min(cm, max(W, H) / 27)                                              # any closer and the arm would be in the lens
    if left:
        light = light[:, ::-1]
    tx, ty = (W - target[0] if left else target[0]), target[1]
    hand, D = Hand(rng), .8 * max(W, H) / cm
    hand.tone = np.array([[.60, .37, .255], [.66, .43, .31], [.52, .305, .20], [.63, .385, .28]][rng.integers(4)], F32)[:, None]
    a, b, c = math.radians(rng.uniform(40, 54)), rng.uniform(14, 20), rng.uniform(-2, 16)
    M = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ turn("x", -b) @ turn("y", c)
    tip = np.array([(tx - W / 2) / cm + .3, (H / 2 - ty) / cm - .8, .64])       # just below what it points at
    eye = M.T @ (np.array([0, 0, D]) - tip) + hand.fingers[0][0][3]
    k = 2
    h, w = H // k, W // k
    yy, xx = np.mgrid[0:h, 0:w].astype(F32) * k + F32(k / 2)
    ray = unit3(np.stack([(xx - W / 2) / F32(cm), (H / 2 - yy) / F32(cm), np.full_like(xx, -D)]))
    Mt, Mf, eye = M.T.astype(F32), M.astype(F32), eye.astype(F32)
    size = F32(k / cm / D)                                                    # of a pixel, at a distance of 1

    def march(d, t, n, eye=eye):
        """How far along the ray the hand is, or where they are closest, and the gap there."""
        best, where, left_ = np.full(t.shape, 9, F32), t.copy(), np.arange(t.size)
        for i in range(n):
            q = hand([eye[j] + t * d[j] for j in range(3)])
            near = q / t < best[left_]
            best[left_[near]], where[left_[near]] = (q / t)[near], t[near]
            t = t + q * F32(.95)
            if i < 3 or i % 3 == 2:                               # go on with those that are not there yet
                go = (np.abs(q) > .004) & (t < 1.4 * D)
                left_, t, d = left_[go], t[go], d[:, go]
                if not t.size:
                    break
        return where, best * where
    with ThreadPoolExecutor(4) as pool:
        def split(f, *arrays, n=120000):
            parts = pool.map(lambda i: f(*(v[..., i:i + n] for v in arrays)), range(0, arrays[0].shape[-1], n))
            return [np.concatenate(v, -1) for v in zip(*parts)]
        turned = lambda R, v: np.tensordot(R, v, 1)
        def block(m):                                    # the pixels to do, neighbours together
            j, i = np.nonzero(m)
            o = np.lexsort((i, j, i >> 7, j >> 7))
            return j[o], i[o]

        def finer(v, f, shape):
            """On a grid s times as fine: the extreme of the nine around, or drawn out evenly."""
            if f:
                v = np.pad(v, 1, mode="edge")
                v = f([v[1 + i:v.shape[0] - 1 + i, 1 + j:v.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
                v = np.repeat(np.repeat(v, s, 0), s, 1)
            else:
                v = scaled(v[..., None], v.shape[1] * s, v.shape[0] * s, Image.BILINEAR)[..., 0]
            return np.pad(v, ((0, s), (0, s)), mode="edge")[:shape[0], :shape[1]]
        # a rough look first, then closer
        local, d, near, s = turned(Mt, ray), None, 1, 4
        for step in (16, 4, 1):
            part = local[:, step // 2::step, step // 2::step]
            shape = part[0].shape
            if d is None:
                t, d = np.full(shape, D * .15, F32), np.zeros(shape, F32)
            else:
                smooth_, solid = (finer(v, None, shape) for v in (t, (d < .02).astype(F32)))
                t, d = finer(np.where(d < .8, t, 99), np.min, shape) - F32(.9 if step == 4 else .25), finer(d, np.min, shape)
                if step == 1:                            # inside the outline this is nearly right already
                    t = np.where(solid > .999, smooth_, t)
            on = block(d < near)
            if not on[0].size:                                                # out of the picture
                return light[:, ::-1] if left else light
            found = split(lambda r, t: march(r, t, 60), part[:, on[0], on[1]], np.maximum(t[on], 1))
            t, d, near = np.full(shape, 99, F32), np.full(shape, 9, F32), .9 if step == 16 else .25
            t[on], d[on] = found
        r = local[:, on[0], on[1]]
        away = unit3(np.array([rng.uniform(-.2, .8), rng.uniform(.35, .9), 1.], F32))        # towards the lamp
        lamp = Mt @ away

        def surface(r, t, d):
            p = np.stack([eye[i] + t * r[i] for i in range(3)])
            n = unit3(sum(np.array(v, F32)[:, None] * hand([p[i] + F32(.03) * v[i] for i in range(3)]) for v in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1))))
            relief, tone, nail = hand.skin(p, n, *hand(p, True)[1:])
            return p, n, relief[None], tone, nail[None], np.clip(1.2 - d / (size * t), 0, 1)[None]

        def shade(p, n):
            ao, dark, q = 1, 1, F32(.25)
            for v, f in ((.35, .55), (.9, .42), (2.0, .26)):
                ao = ao - f * np.clip(1 - hand([p[i] + F32(v) * n[i] for i in range(3)]) / F32(v), 0, 1)
            for _ in range(8):
                e = hand([p[i] + F32(.06) * n[i] + q * lamp[i] for i in range(3)])
                dark = np.minimum(dark, np.clip(.5 + 3.2 * e / q, 0, 1))
                q = q + np.clip(e, .15, 1.6)
            return np.clip(ao, .08, 1)[None], smooth(dark, 0, 1)[None]
        p, n, relief, tone, nail, cover = split(surface, r, t[on], d[on], n=120000)
        # what the glass throws back of the underside
        near = np.hypot(xx[2::4, 2::4] - F32(tx), yy[2::4, 2::4] - F32(ty)) / F32(cm)
        up = np.stack([ray[0], ray[1], -ray[2]])[:, 2::4, 2::4]
        got = block(near < 9)
        below_ = (Mt @ (np.array([0, 0, -D]) - tip) + hand.fingers[0][0][3]).astype(F32)
        q, gap = split(lambda r, t: march(r, t, 30, below_), turned(Mt, up)[:, got[0], got[1]], np.full(got[0].size, D * 1.0, F32))
        ghost = np.zeros(near.shape, F32)
        ghost[got] = np.clip(1 - gap / .06, 0, 1) * smooth(-near[got], -9, -5) * (1 - .55 * smooth(q * -up[2][got] * -1 - D, 0, 4))
        ghost = np.asarray(Image.fromarray(blur(ghost, .8)).resize((w // 4 * 4 * k, h // 4 * 4 * k), Image.BICUBIC))
        ghost = np.pad(ghost, ((0, H - ghost.shape[0]), (0, W - ghost.shape[1])), mode="edge")[..., None]
        few = np.nonzero((on[0] % 3 == 1) & (on[1] % 3 == 1))[0]            # shade has no fine detail
        ao, open_ = split(shade, p[:, few], n[:, few], n=120000)

    def sparse(v):
        out = np.zeros((2, h // 3 + 1, w // 3 + 1), F32)
        out[0][on[0][few] // 3, on[1][few] // 3], out[1][on[0][few] // 3, on[1][few] // 3] = v[0], 1
        for q in (0, 1):                                 # past the outline too
            wide = [blur(out[i], .8) for i in (0, 1)]
            out = np.where(out[1] > .5, out, np.stack([wide[0] / np.maximum(wide[1], 1e-4), wide[1] > .02]))
        a = np.asarray(Image.fromarray(out[0]).resize((out.shape[2] * 3, out.shape[1] * 3), Image.BILINEAR))
        return a[on][None]
    ao, open_ = sparse(ao), sparse(open_)

    def grid(v, fill=0):
        out = np.full((len(v), h, w), fill, F32)
        out[:, on[0], on[1]] = v
        return out
    p, n = turned(Mf, p - hand.fingers[0][0][3].astype(F32)[:, None]) + tip.astype(F32)[:, None], turned(Mf, n)
    # bend the normals by the slope of the relief
    P, N, B = grid(p), grid(n), grid(relief)[0]
    pu, pv, bu, bv = np.gradient(P, axis=2), np.gradient(P, axis=1), np.gradient(B, axis=1), np.gradient(B, axis=0)
    cross = lambda a, b: np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
    r1, r2 = cross(pv, N), cross(N, pu)
    det = dot3(pu, r1)
    slope = (bu * r1 + bv * r2) / np.where(np.abs(det) < 1e-9, 1e-9, det)
    slope *= np.minimum(1, .45 / (np.sqrt(dot3(slope, slope)) + 1e-6))
    bent = unit3(N - slope)[:, on[0], on[1]]
    see = -ray[:, on[0], on[1]]
    whole = Image.fromarray(grid(cover)[0]).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))       # no slits between one finger and the next
    cover = np.maximum(cover, np.asarray(whole)[on])
    # light: the lamp, the room behind the viewer, the screen under it
    key, face = room * .80, blur(light[::4, ::4], 2.2 * cm / 4)
    spot = lambda x, y: face[np.clip(H / 2 - y * cm, 0, H - 1).astype(np.int32) // 4, np.clip(x * cm + W / 2, 0, W - 1).astype(np.int32) // 4].T
    below = .6 * spot(p[0] + n[0] * 2, p[1] + n[1] * 2) + .4 * glow[:, None]
    wrap = np.array([.30, .14, .09], F32)[:, None]
    nl = dot3(bent, away)
    fall = np.clip((nl + wrap) / (1 + wrap), 0, 1) ** 1.25 * np.clip(open_ + wrap * .5, 0, 1)
    E = key[:, None] * fall + room[:, None] * (.42 * (.55 + .45 * bent[2])) * ao ** np.array([.8, 1, 1.05], F32)[:, None] + below * (.80 * np.clip(.42 - .58 * bent[2], 0, 1)) * ao
    # which seeps through the skin, red the furthest
    G, C = grid(E), np.maximum(grid(cover)[0], 0)
    soaked = np.stack([blur(G[i] * C, q * cm / k) / np.maximum(blur(C, q * cm / k), .02) for i, q in enumerate((.20, .085, .05))])[:, on[0], on[1]]
    E = .38 * E + .62 * soaked
    # and the sheen on it
    nv = np.clip(dot3(bent, see), .02, 1)
    half = unit3(away[:, None] + see)
    nh, rough = np.clip(dot3(bent, half), 0, 1), .50 - .28 * nail
    ggx = rough ** 4 / (np.pi * (nh * nh * (rough ** 4 - 1) + 1) ** 2)
    F = (.030 + .03 * nail) + .5 * (1 - nv) ** 5
    back = 2 * nv * bent - see
    sky = np.where(back[2] > 0, room[:, None] * .7, below)
    sheen = key[:, None] * (np.pi * .25 * F * ggx * np.clip(nl, 0, 1) * open_) + sky * F * .55 * ao

    colour = tone * E + sheen
    # out of focus the further it is from the glass
    im = np.concatenate([grid(np.clip(colour, 0, 4) * cover), grid(cover)]).transpose(1, 2, 0)
    deep = np.clip(blur(grid(np.maximum(p[2:], 0) * cover)[0], 4) / np.maximum(blur(im[..., 3], 4), .02), 0, D * .7)
    wide = .09 * .8 * max(W, H) / D * deep / (D - deep) / k                 # as for the room
    steps = [.55, 1.5, 3, 6, 12]
    layers, out = [blur(im, q) for q in steps], 0
    for i, q in enumerate(steps):
        lo, hi = steps[max(i - 1, 0)], steps[min(i + 1, 4)]
        up = np.clip((wide - lo) / max(q - lo, 1e-6), 0, 1) if i else 1
        out = out + layers[i] * (up * (1 - (np.clip((wide - q) / max(hi - q, 1e-6), 0, 1) if i < 4 else 0)))[..., None]
    out = scaled(out, W, H)
    light = light + ghost * .05 * (hand.tone[:, 0] * (glow * .85 + room * .12) - room * .45)
    light = light * (1 - np.clip(out[..., 3:], 0, 1)) + np.maximum(out[..., :3], 0)
    return light[:, ::-1] if left else light


# ---- toy sights ----

def bokeh(im, r):
    """What a round aperture makes of things out of focus: every point becomes a disc of radius r."""
    if r < .6:
        return im
    n = int(math.ceil(r)) + 1
    im = np.pad(im, ((n, n), (n, n), (0, 0)), mode="edge")
    h, w = im.shape[:2]
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    d = np.zeros((h, w), F32)
    d[:2 * n + 1, :2 * n + 1] = np.clip(r + .5 - np.hypot(x, y), 0, 1) * (1 + .25 * smooth(np.hypot(x, y) / r, .7, 1))       # a little brighter at the rim, as phones have it
    f = np.fft.rfft2(np.roll(d / d.sum(), (-n, -n), (0, 1)))[..., None]
    return np.fft.irfft2(np.fft.rfft2(im, axes=(0, 1)) * f, (h, w), axes=(0, 1))[n:-n, n:-n].astype(F32)


def sight(light, rng, kind, room, gain):
    """The same picture through a toy sight held to the lens: 红点镜 or 瞄准镜. gain: what light will be multiplied by later."""
    H, W = light.shape[:2]
    L, dot = max(W, H), kind == "红点镜"
    q = max(1, round(L / 540))
    w, h, F = W // q, H // q, .8 * L                                        # the sight itself is a blur, so it is worked out small
    small = scaled(light, w, h, Image.BOX)
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    X, Y = ((xx + .5) * q - W / 2) / F32(F), ((yy + .5) * q - H / 2) / F32(F)
    lamp = np.array([rng.uniform(-.6, .6), -.8], F32)
    if dot:
        near, deep = rng.uniform(5.6, 6.2), rng.uniform(2.3, 2.9)            # cm from the lens to the back of it, and its length
        ox, oy, ax, ay = rng.uniform(-.25, .25), rng.uniform(.05, .35), rng.uniform(-.05, .05), rng.uniform(-.03, .03)
        flare, mag = rng.uniform(.7, 1.1), rng.uniform(2.0, 2.2)
    else:
        near, deep = rng.uniform(5.2, 5.8), 2.1
        ox, oy, ax, ay = rng.uniform(-.9, .3), rng.uniform(-.1, .3), rng.uniform(-.06, .06), rng.uniform(-.05, .05)
        mag = rng.uniform(2.0, 2.25)

    def at(z):                                                                # cm from the axis of the sight, at that depth
        return X * F32(z) - F32(ox + ax * (z - near)), Y * F32(z) - F32(oy + ay * (z - near))

    def soft(z):                                                              # radius of the disc a point there becomes
        return .15 * F * (1 / z - 1 / 45) / q

    def outside(x, y):
        if dot:
            return box(x, y - 5.65, 2.75 + flare * smooth(y, -.6, 3.2), 8, .95)
        return np.hypot(x, y) - 2.65

    def inside(x, y, z):
        if dot:
            return box(x, y, 2.18 - .08 * smooth(z, near + deep - .4, near + deep), 1.72 - .08 * smooth(z, near + deep - .4, near + deep), .55)
        return np.hypot(x, y) - (2.12 - .17 * smooth(z, near, near + deep))
    far = near + deep
    tint = np.array([.029, .029, .031], F32) if dot else np.array([.026, .026, .028], F32)
    cast = blur(small, w / 40)                                                # a blurred room, for the walls to mirror
    view = bokeh(small, .0085 * L / q)
    out, depths = view, np.linspace(far, near, 9 if dot else 7)
    behind, parts = [], []
    if not dot:                                                               # turret and mount on top of the tube, further off
        for z in (17., 15.5, 14.):
            x, y = at(z)
            e = np.minimum(box(x, y + 3.6, 1.5, 1.7, .25), np.minimum(box(x - .2, y + 5.2, 2.6, .55, .3), box(x + 4.0, y + .2, .7, 1.0, .2)))
            ridge = 1 + .5 * np.sin(x * 14) * smooth(-y, 4.4, 4.6)
            behind.append((z, e, tint * room * (1.1 + 1.6 * smooth(e, -.22, -.04))[..., None] * ridge[..., None]))
    for i, z in enumerate(depths):
        x, y = at(z)
        o, n = outside(x, y), inside(x, y, z)
        gx, gy = np.gradient(n, axis=1), np.gradient(n, axis=0)
        s = np.sqrt(gx * gx + gy * gy) + 1e-6
        gx, gy = gx / s, gy / s
        edge = np.maximum(o, -n)
        if i < len(depths) - 1:                                               # the wall of the tube, seen along it: half a mirror
            back = np.maximum(n, 0) * F32(F / z / q)
            mir = look(cast, xx - 2.2 * gx * back - 6 * gx, yy - 2.2 * gy * back - 6 * gy)
            t = i / (len(depths) - 1)
            lit = tint * (room * (.35 + .9 * np.clip(gy, 0, 1) + .5 * t)[..., None] + cast * .5) + mir * ((.15 if dot else .035) * (1 - t) ** 1.5 + .012)
        else:                                                                 # the rubber end, round at its edges
            a, b = smooth(o, -.42, -.02), smooth(-n, -.34, 0)
            gox, goy = np.gradient(o, axis=1), np.gradient(o, axis=0)
            s = np.sqrt(gox * gox + goy * goy) + 1e-6
            nx, ny = a * gox / s - b * gx, a * goy / s - b * gy
            up = np.clip((nx * lamp[0] + ny * lamp[1]), 0, 1)
            lit = tint * room * (.85 + 3.4 * up ** 1.6 - .25 * smooth(y, 0, 4))[..., None] + .02 * room * (a ** 3 * up)[..., None]
            lit = lit * (1 + .05 * noise(rng, h, w, 3) * (1 - a))[..., None]
        parts.append((z, edge, lit.astype(F32)))
    with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
        def layer(p):
            z, e, c = p
            m = np.clip(.5 - e * F32(F / z / q), 0, 1)[..., None]
            return bokeh(np.concatenate([c * m, m], 2), soft(z))
        rings, behind = list(pool.map(layer, parts)), list(pool.map(layer, behind))
        # through the glass
        x, y = at(far + .3)
        cx, cy = (ox + ax * deep) / far * F + W / 2, (oy + ay * deep) / far * F + H / 2
        less = scaled(light, round(W / mag), round(H / mag), Image.BOX)
        V, U = np.mgrid[0:H, 0:W].astype(F32)
        U, V = (U - F32(cx)) / F32(L), (V - F32(cy)) / F32(L)
        rr = U * U + V * V
        sx, sy = rng.uniform(-.01, .01), rng.uniform(-.045, -.02) if dot else rng.uniform(-.03, 0)
        bend = .9 if dot else -.8

        def colour(c):
            f = L * (1 + bend * rr * (1 + (c - 1) * .10) + (c - 1) * .0018)
            u, v = (U + F32(sx)) * f + less.shape[1] / 2 - .5, (V + F32(sy)) * f + less.shape[0] / 2 - .5
            in_ = np.clip(np.minimum(np.minimum(u, less.shape[1] - 1 - u), np.minimum(v, less.shape[0] - 1 - v)) / 14 + 1, 0, 1)
            past = look(cast[..., c:c + 1], u * w / less.shape[1], v * h / less.shape[0])[..., 0]      # what the photo does not show
            return look(less[..., c:c + 1], u, v)[..., 0] * in_ + past * (1 - in_)
        inner = np.stack(list(pool.map(colour, range(3))), 2)
    ghost = np.roll(bokeh(small, 5), (-int(.03 * h), int(.05 * w)), (0, 1))
    haze = room * (.012 + .010 * smooth(-Y, -.2, .2))[..., None]
    if dot:
        glass = np.array([.80, .88, .90], F32)
        extra = haze * 1.6 + ghost * .035
    else:
        glass = np.array([.86, .90, .84], F32)
        extra = haze * .6
    up = lambda a: scaled(a, W, H)
    inner = inner * glass
    if not dot:                                                               # only where the eye relief is right does it show anything
        R = np.sqrt(rr)
        size = rng.uniform(.198, .218)
        px, py = rng.uniform(-.05, .05), rng.uniform(-.04, .04)
        stop = smooth(size - R, -.0015, .0015) * (1 - .5 * smooth(R, size * .7, size))
        shade = smooth(size * 1.22 - np.sqrt((U - px) ** 2 + (V - py) ** 2), 0, .055)
        hair = np.minimum(np.abs(U - F32(.004)), np.abs(V + F32(.003)))
        long = np.maximum(np.abs(U - F32(.004)), np.abs(V + F32(.003)))
        thin = np.where(long > size * .62, .0030, .0006)
        inner = inner * (stop * shade * (1 - .93 * smooth(thin - hair, -.0004, .0004)))[..., None]
        inner += (np.exp(-((R - size * 1.012) / .0035) ** 2) * .05 * shade)[..., None] * glass * blur(small, w / 10).mean()
    else:                                                                     # the reticle hangs in the air, as sharp as the screen
        u, v = (U - F32(rng.uniform(-.035, .035))) * 1000, (V - F32(rng.uniform(-.03, .03))) * 1000
        line = lambda d, t: np.clip((max(t, 900 / L) - np.abs(d)) * L / 1000 + .5, 0, 1)
        if rng.random() < .5:                                                 # a lozenge with ticks
            e = (np.abs(u) + np.abs(v)) * .7071
            mark = np.maximum(line(e - 9, 1.3), np.maximum(line(u, .8) * line(np.abs(v) - 16.5, 4), line(v, .8) * line(np.abs(u) - 16.5, 4)))
        else:                                                                 # a ring with a dot
            e = np.hypot(u, v)
            mark = np.maximum(line(e - 24, 1.2), np.maximum(line(e, 2.0), np.maximum(line(u, .9) * line(np.abs(v) - 27, 4), line(v, .9) * line(np.abs(u) - 27, 4))))
        ink = np.array([[.10, 1., .22], [1., .07, .04]][int(rng.random() < .4 or inner[int(cy) - h // 8:int(cy) + h // 8, int(cx) - w // 8:int(cx) + w // 8].mean() * gain > .25)], F32) / gain
        glow = scaled(blur(scaled(mark[..., None], w, h, Image.BOX), 2.2) * .9 + blur(scaled(mark[..., None], w, h, Image.BOX), 9) * .5, W, H)
        inner = inner * (1 - .97 * np.clip(mark[..., None] + .5 * glow, 0, 1)) + ink * (1.5 * mark[..., None] + glow)
    # the glass is as wide as the tube
    e = inside(x, y, far)
    m = np.clip(.5 - (e - .3) * F32(F / far / q), 0, 1)[..., None]            # and a little under it
    hole = np.clip(up(bokeh(m, soft(far))), 0, 1)
    for r in behind:
        out = out * (1 - r[..., 3:]) + r[..., :3]
    light = up(out) * (1 - hole) + (inner + up(extra)) * hole
    for r in rings:
        r = up(r)
        light = light * (1 - np.clip(r[..., 3:], 0, 1)) + np.maximum(r[..., :3], 0)
    return light.astype(F32)


# ---- words, and the camera app ----

HAN = ("/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc", "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
       os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "msyh.ttc"), os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "simhei.ttf"),
       *(d + "/**/" + name for name in ("NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", "SourceHanSans*-Regular.*", "NotoSansCJK*", "NotoSansSC*", "wqy-*.tt[cf]", "DroidSansFallback*")
         for d in ("/usr/share/fonts", str(Path.home() / ".local/share/fonts"), str(Path.home() / ".fonts"))))


@lru_cache(None)
def han(size):
    """A plain font with Chinese in it, or None."""
    for path in (p for name in HAN for p in sorted(glob.glob(name, recursive=True))):
        first = None
        for i in range(40):                                                   # a collection: the simplified one of ordinary weight
            try:
                f = ImageFont.truetype(path, size, index=i)
            except OSError:
                break
            first = first or f
            family, weight = f.getname()
            if family[:1] != "." and not any(v in family for v in ("TC", "HK", "MO", "JP", "KR", "Mono")) and weight in ("Regular", "W3", "Medium"):
                return f
        if first:
            return first
    return None


def caption(photo, rng, edge=None, text="我想要这个"):
    """edge: whether the letters need an outline. Returns the photo and whether they got one."""
    W, H = photo.size
    size = int(min(.118 * W, .86 * W / max(1, len(text)), .16 * H))
    f = han(size)
    if not f:
        return photo, edge
    photo = photo.copy()
    x, y = W * rng.uniform(.49, .55), H * rng.uniform(.84, .88)
    if edge is None:
        under = photo.crop([int(v) for v in (x - 2.5 * size, y - size / 2, x + 2.5 * size, y + size / 2)])
        edge = np.percentile(np.asarray(under.convert("L").resize((40, 10), Image.BOX)), 92) > 150
    ImageDraw.Draw(photo).text((x, y), text, (255, 255, 255), font=f, anchor="mm", stroke_width=max(1, size // 22) if edge else 0, stroke_fill=(0, 0, 0))
    return photo, edge


def camera_app(photo, rng):
    """A screenshot of the phone's camera app while it is pointed at the screen. The app stays upright when the phone is turned."""
    lying = photo.width >= photo.height
    if lying:
        photo = photo.transpose(Image.ROTATE_270)
    u = min(1260, max(720, photo.width)) / 1080                               # the app is laid out 1080 wide
    n = lambda v: int(round(v * u))
    photo = ImageOps.fit(photo, (n(1080), n(1440)), Image.LANCZOS)
    top = 216
    im = Image.new("RGB", (n(1080), n(2340)))
    im.paste(photo, (0, n(top)))
    white, yellow = (255, 255, 255), (255, 204, 40)

    def icon(x, y, r, draw, colour=white, alpha=1.):
        """draw(d, k) on a square from -1 to 1 at four times the size; k: pixels to the unit."""
        k = r * u * 4
        s = int(k * 2) // 4 * 4 + 4
        m = Image.new("L", (s, s))
        d = ImageDraw.Draw(m)
        c = s / 2
        P = lambda *p: [(c + a * k, c + b * k) for a, b in zip(p[::2], p[1::2])]
        draw(d, k, P)
        m = m.resize((s // 4, s // 4), Image.LANCZOS)
        if alpha < 1:
            m = m.point(lambda v: int(v * alpha))
        im.paste(colour, (n(x) - s // 8, n(y) - s // 8), m)
    line = lambda d, p, w, v=255: (d.line(p, v, max(1, int(w)), "curve"), [d.ellipse([a - w / 2, b - w / 2, a + w / 2, b + w / 2], v) for a, b in (p[0], p[-1])])

    def ring(d, P, r, w, k, v=255):
        d.ellipse(P(-r, -r, r, r), outline=v, width=max(1, int(w * k)))

    def arc(d, P, k, r, a, b, w):
        line(d, P(*[f(math.radians(a + (b - a) * i / 40)) * r for i in range(41) for f in (math.cos, math.sin)]), w * k)

    def flash(off):
        def draw(d, k, P):
            d.polygon(P(.22, -1, -.62, .16, -.08, .16, -.22, 1, .62, -.18, .10, -.18), 255)
            if off:
                line(d, P(-.78, -.74, .78, .74), .27 * k, 0)
                line(d, P(-.78, -.74, .78, .74), .12 * k)
        return draw

    def timer(d, k, P):
        arc(d, P, k, .80, -62, 242, .13)
        line(d, P(0, -.98, 0, -.52), .13 * k)
        line(d, P(-.34, -.30, .06, .10), .15 * k)

    def live(d, k, P):
        ring(d, P, .30, .30, k)
        ring(d, P, .58, .11, k)
        for i in range(24):
            a = i * math.pi / 12
            x, y = .88 * math.cos(a), .88 * math.sin(a)
            d.ellipse(P(x - .06, y - .06, x + .06, y + .06), 255)

    def gear(d, k, P):
        p = []
        for i in range(8):
            for q, r in ((-.30, .72), (-.19, .95), (.19, .95), (.30, .72)):
                a = (i + q) * math.pi / 4
                p += [r * math.cos(a), r * math.sin(a)]
        d.polygon(P(*p), 255)
        d.ellipse(P(-.60, -.60, .60, .60), 0)
        ring(d, P, .66, .13, k)
        ring(d, P, .30, .13, k)

    def swap(d, k, P):
        for a in (0, 180):
            arc(d, P, k, .72, a + 22, a + 150, .13)
            x, y = .72 * math.cos(math.radians(a + 22)), .72 * math.sin(math.radians(a + 22))
            s = 1 if a == 0 else -1
            d.polygon(P(x - .30 * s, y + .02 * s, x + .30 * s, y + .10 * s, x + .06 * s, y - .36 * s), 255)
    f = lambda size: han(n(size)) or ImageFont.load_default(n(size))
    d = ImageDraw.Draw(im)
    word = lambda x, y, s, size, c=white: d.text((n(x), n(y)), s, c, font=f(size), anchor="mm")
    y = 128
    icon(110, y, 38, flash(rng.random() < .75))
    icon(282, y, 32, live, yellow)
    word(454, y, "HDR", 40)
    word(626, y, "4:3", 40)
    icon(798, y, 34, timer)
    icon(970, y, 34, gear)
    if rng.random() < .5:                                                     # lines to hold it straight by, much use they were
        grid = Image.new("L", im.size)
        g = ImageDraw.Draw(grid)
        for i in (1, 2):
            g.line([n(360 * i), n(top), n(360 * i), n(top + 1440) - 1], 90, max(1, n(2)))
            g.line([0, n(top + 480 * i), n(1080), n(top + 480 * i)], 90, max(1, n(2)))
        im.paste(white, mask=grid)
    fx, fy, colour = rng.uniform(300, 760), top + rng.uniform(420, 940), [white, yellow][rng.integers(2)]

    def square(d, k, P):
        for a in (-1, 1):
            for b in (-1, 1):
                line(d, P(.96 * a, .62 * b, .96 * a, .96 * b, .62 * a, .96 * b), .035 * k)
    icon(fx, fy, 88, square, colour)

    def sun(d, k, P):
        d.ellipse(P(-.42, -.42, .42, .42), 255)
        for i in range(8):
            a = i * math.pi / 4
            line(d, P(.66 * math.cos(a), .66 * math.sin(a), .92 * math.cos(a), .92 * math.sin(a)), .14 * k)
    icon(fx + 128, fy, 22, sun, colour)
    disc = lambda d, k, P: d.ellipse(P(-.98, -.98, .98, .98), 255)
    for x, s, r, size in ((430, ".6", 34, 30), (540, "1x", 44, 34), (650, "2", 34, 30)):
        icon(x, top + 1440 - 84, r, disc, (0, 0, 0), .45)
        word(x, top + 1440 - 84, s, size, yellow if s == "1x" else white)
    y = top + 1440 + 84
    for i, s in enumerate(("夜景", "人像", "照片", "视频", "专业", "更多") if han(n(40)) else ("Night", "Portrait", "Photo", "Video", "Pro", "More")):
        word(540 + (i - 2) * 158, y, s, 40 if s > "z" else 34, yellow if i == 2 else (214, 214, 214))
    icon(540, y + 42, 6, disc, yellow)
    y += 236
    icon(540, y, 108, lambda d, k, P: (ring(d, P, .98, .065, k), d.ellipse(P(-.84, -.84, .84, .84), 255)))
    icon(884, y, 66, disc, (44, 44, 46))
    icon(884, y, 36, swap)
    # the last one did not come out well either
    s = n(132)
    a = float(rng.uniform(.30, .5))
    x0, y0 = (int(rng.uniform(.1, .9) * v * (1 - a)) for v in photo.size)
    last = photo.crop((x0, y0, x0 + int(photo.width * a), y0 + int(photo.width * a))).rotate(float(rng.uniform(-14, 14)), Image.BICUBIC)
    c = last.width // 7
    last = last.crop((c, c, last.width - c, last.height - c)).resize((s, s), Image.LANCZOS)
    m = Image.new("L", (s * 4, s * 4))
    ImageDraw.Draw(m).ellipse([4, 4, s * 4 - 5, s * 4 - 5], 255)
    im.paste(last, (n(196) - s // 2, n(y) - s // 2), m.resize((s, s), Image.LANCZOS))
    return im.transpose(Image.ROTATE_90) if lying else im


# ---- the camera ----

def jpeg(photo, quality=88):
    f = io.BytesIO()
    photo.save(f, "JPEG", quality=quality, comment=b"gufa-jieping: simulated photo of a screen")
    return f.getvalue()


def turn(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis])


SCREENS = (4 / 3, 1.5, 1.538, 1.547, 1.6, 16 / 9, 2.37, 2.389)


def opaque(image):
    """Upright, eight bits, and white where it was see-through."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):
        image = Image.fromarray(np.clip(np.asarray(image, np.float64) / 257, 0, 255).astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("RGB")


def opened(path):
    """The picture in a file, read to its end."""
    try:
        im = Image.open(path)
        im.load()
        return im
    except (SyntaxError, ValueError) as e:                                    # what Pillow says to some broken ones
        raise OSError(e)


def portrait(path):
    """The picture of who is mirrored in the screen: cropped to what is left of it if the background was taken out."""
    with opened(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
    solid = im.getchannel("A").point(lambda v: 255 * (v > 127))
    if solid.histogram()[0] < .02 * im.width * im.height:
        im.putalpha(255)
    elif solid.getbbox():
        im = im.crop(solid.getbbox())
    else:
        raise OSError("%s 是全透明的" % path)
    im.thumbnail((1600, 1600), Image.LANCZOS)
    return im


def is_whole(image):
    """Does this look like a picture of an entire screen?"""
    return image.width >= 1200 and min(abs(image.width / image.height / a - 1) for a in SCREENS) < .004


def framed(image):
    """A part of a screen, as it looks when it is opened on one."""
    if .4 < image.width / image.height < 4 and is_whole(image):
        return image
    image = image.copy()
    image.thumbnail((2400, 2400), Image.LANCZOS)
    w = max(1440, math.ceil(max(image.width, image.height * 1.6) * 1.12))
    k = min(3, max(1, .8 * w / max(image.width, image.height * 1.6)))
    image = image.resize((max(1, round(image.width * k)), max(1, round(image.height * k))), Image.LANCZOS)
    a = np.asarray(image)
    page = Image.new("RGB", (w, round(w / 1.6)), tuple(int(v) for v in np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), 0)))
    page.paste(image, ((page.width - image.width) // 2, (page.height - image.height) // 2))
    return page


class View:
    """Where the phone is and which way it looks. right and down are for one pixel."""

    def __init__(self, C, right, down, ahead, W, H, F, barrel):
        self.C, self.right, self.down, self.ahead = C.astype(F32), (right / F).astype(F32), (down / F).astype(F32), ahead.astype(F32)
        self.W, self.H, self.F, self.barrel, self.D = W, H, F, barrel, float(C[2] / max(.2, -ahead[2]))

    def rays(self, x, y):
        x, y = x - self.W / 2, y - self.H / 2
        q = 1 + self.barrel * (x * x + y * y) / max(self.W, self.H) ** 2
        return x * q, y * q

    def on_screen(self, x, y):
        x, y = self.rays(x, y)
        C, right, down, ahead = self.C, self.right, self.down, self.ahead
        q = -(ahead[2] + x * right[2] + y * down[2])
        q = C[2] / np.where(q < 1e-4, F32(1e-4), q)                           # past the horizon, far away
        return C[0] + q * (ahead[0] + x * right[0] + y * down[0]), C[1] + q * (ahead[1] + x * right[1] + y * down[1])

    def pixel(self, p):
        """Where a point in the room ends up in the photo, near enough."""
        q = np.asarray(p) - self.C
        far = max(1e-3, float(q @ self.ahead))
        return np.array([q @ self.right, q @ self.down]) * self.F ** 2 / far


class Scene:
    """A computer with a screenshot on it, a room, and somebody with a phone."""

    def __init__(self, image, style="稳拍", device=None, seed=None, whole=None, me=None, effects=None):
        self.style, self.s, self.rng = style, STYLES[style], np.random.default_rng(seed)
        effects = {} if effects is None else effects
        self.moire = effects.get("moire", 100) / 100
        reflection = effects.get("reflection", 100) / 100
        s, rng, image = self.s, self.rng, opaque(image)
        if s.get("computer"):                                                 # there is nothing to see without one
            image, whole = image if whole and min(image.size) >= 100 and .4 < image.width / image.height < 4 else framed(image), True
        bare = not (is_whole(image) if whole is None else whole)              # part of a screen: nothing but that part
        self.bare = bare = bare or min(image.size) < 100 or not .4 < image.width / image.height < 4         # nor is there a screen of such a shape
        k = min(1, 1920 / image.width, 1920 / image.height)
        if bare:                                                              # a small part is shown by finer pixels
            k = max(k, min(4, 1300 / max(image.size)))
        self.image, size = image, (max(2, round(image.width * k)), max(2, round(image.height * k)))
        pw, ph = size
        aspect = pw / ph
        lap = rng.random() < .65 and (bare or 1.3 < aspect < 1.9)
        self.dev = dev = Device(device or ("笔记本" if lap else "显示器"), 1.6 if bare else aspect, rng, bare)
        if bare:
            dev.w, dev.h = (dev.w * v / k / max(1920, *image.size) for v in (pw, ph))
        self.show(size)
        near = lambda v: v * rng.uniform(.6, 1.35) * rng.choice([-1, 1])
        yaw, pitch, roll = near(s["yaw"]), near(s["pitch"]), near(s["roll"])
        if bare:
            yaw, pitch, roll = yaw * .8, pitch * .8, roll * .6
        else:
            pitch = abs(pitch)
        if s.get("high"):                                                     # from up there one would see that the mug is flat
            dev.mug, dev.books = (900,) + dev.mug[1:], (900,) + dev.books[1:]
            pitch, yaw = s["high"] + rng.uniform(-4, 4), yaw * 1.5
        yaw = effects.get("yaw", yaw)
        pitch = effects.get("pitch", pitch)
        roll = effects.get("roll", roll) + s.get("quarter", 0) * rng.choice([-1, 1])
        close = s["fill"] > 1
        frame = 4 / 3 if not bare or s.get("app") and aspect >= 1 else 3 / 4 if s.get("app") else float(np.clip(aspect, .4, 3))
        if bare and s.get("quarter"):
            frame = 1 / frame
        fw, fh = (.80, .80 / frame) if frame >= 1 else (.80 * frame, .80)      # the frame, for a focal length of .8 of its long side
        fw, fh = 1.25 * fw, 1.25 * fh                                         # now for a focal length of .8
        R = turn("y", yaw) @ turn("x", -pitch)
        a = math.radians(roll)
        self.right, self.down, self.ahead = R @ [math.cos(a), math.sin(a), 0], R @ [-math.sin(a), math.cos(a), 0], R @ [0, 0, -1]
        room_below = 0 if bare else (dev.chin - dev.top) / 2 + (1.3 if dev.lap else 1.8)
        aim = np.array([rng.uniform(-.012, .012) * dev.w, rng.uniform(-.012, .012) * dev.h + room_below, 0])
        if close:                                                             # too close to fit: the top left matters most
            aim = np.array([-(1 - .92 / s["fill"]) * dev.w / 2, -(1 - .85 / s["fill"]) * dev.h / 2, 0])
        across = (dev.h, dev.w) if s.get("quarter") else (dev.w, dev.h)
        D = .8 * max(across[0] / fw, across[1] / fh) / (s["fill"] if not bare else max(1, s["fill"] * .87))
        if not close:                                                         # step back until all of it is in the picture
            for _ in range(60):
                corners = np.array([[x * dev.w / 2, y * dev.h / 2, 0] for x in (-1, 1) for y in (-1, 1)]) - (aim - self.ahead * D)
                q = np.abs(corners @ np.stack([self.right / fw, self.down / fh], 1)) * .8 / (corners @ self.ahead)[:, None]
                if q.max() < .5 * (.985 if bare else .99):
                    break
                D *= 1.01
        self.fw, self.fh, self.D, self.aim = fw, fh, D, aim
        self.C = aim - self.ahead * D
        up = math.radians(s.get("up", 0))                                     # then it looks up from there
        self.down, self.ahead = self.down * math.cos(up) + self.ahead * math.sin(up), self.ahead * math.cos(up) - self.down * math.sin(up)
        self.beat = rng.uniform(.985, 1.015)
        self.room = np.array([1.06, 1., .91], F32) * rng.uniform(.20, .42)
        mean = self.mean
        gain = float(np.clip(.60 / (mean.mean() + .12), .70, 2.9))            # what the phone's metering does
        self.gain = gain * s.get("gain", 1)
        if s.get("veil"):                                                     # burnt out, but not so far that nothing is left
            self.gain = min(self.gain, 14, max(1.5, .42 / max(.001, float(np.median(self.screen.mean(2))))))
        self.mirror = Mirror(dev, self.C - max(0, 16 - D) * (aim - self.C) / D, self.room, mean, rng, fw >= fh, a, me)
        if reflection != 1:
            self.mirror.im *= reflection
        self.lamp = None
        if bare and rng.random() < .6 and not s.get("flash"):                          # a lamp, smeared by the surface of the screen
            self.lamp = (rng.uniform(-.1, .36) * dev.w, rng.uniform(-.36, -.12) * dev.h, rng.uniform(.09, .12) * dev.w, rng.uniform(.2, .5), rng.uniform(.35, .6) * reflection / gain ** 1.5)
        self.shake, self.turnby = s["shake"] * rng.uniform(.8, 1.3), rng.uniform(0, 2 * math.pi)
        if "blur" in effects:
            self.shake = effects["blur"] * .2
        self.barrel, self.bend = rng.uniform(.025, .045), rng.uniform(-.8, .8)
        self.warm = np.array([rng.uniform(.93, .99), 1, rng.uniform(1.01, 1.08)], F32)
        self.fix = None
        if s.get("flash"):                                                    # it finds every speck of dust
            self.dust = blur((rng.random((900, 1400), F32) > .9965) * rng.random((900, 1400), F32) ** 3, .8)[..., None] * 3 + .05 * np.abs(noise(rng, 900, 1400, 60))[..., None]

    def show(self, size):
        """Put the screenshot on a screen of that many pixels."""
        if getattr(self, "size", None) == size:
            return
        pw, ph = self.size = size
        self.screen = screen = linear(self.image.resize(size, Image.LANCZOS) if size != self.image.size else self.image)
        self.mean, self.m = screen.mean((0, 1)), 0
        if self.bare:
            self.m = m = max(24, int(.12 * max(pw, ph)))                      # past the edge there is more of the same colour
            self.screen = np.empty((ph + 2 * m, pw + 2 * m, 3), F32)
            self.screen[:] = np.median(np.concatenate([screen[0], screen[-1], screen[:, 0], screen[:, -1]]), 0)
            self.screen[m:-m, :m], self.screen[m:-m, -m:] = np.median(screen[:, 0], 0), np.median(screen[:, -1], 0)
            self.screen[:m, m:-m], self.screen[-m:, m:-m] = np.median(screen[0], 0), np.median(screen[-1], 0)
            self.screen[m:-m, m:-m] = screen

    def view(self, most=2400, move=None):
        """most: pixels along the long side. move: x, y, z in cm, then pan, tilt and roll in degrees."""
        pw, ph = self.size
        # one photosite to a pixel of the screen: there the two grids beat in the widest bands
        long = self.beat * pw / self.dev.w * self.D / .8 * (2.1 if self.s["fill"] > 2 else 1)
        if long > most:
            k = most / long
            if move is None and (not self.bare or most < 2400) and round(pw * k) < pw:       # never in the middle of a clip
                self.show((max(2, round(pw * k)), max(2, round(ph * k))))
            long = most if not self.bare or most < 2400 else long
        W, H = (max(4, int(v / max(self.fw, self.fh) * long) // 4 * 4) for v in (self.fw, self.fh))
        F, D = .8 * max(W, H), self.D
        C, right, down, ahead = self.C, self.right, self.down, self.ahead
        if D < 16:                                                            # a phone cannot focus any closer, so it zooms in
            F, C = F * 16 / D, C - (16 - D) * (self.aim - self.C) / D
        if move is not None:
            C = C + np.array(move[:3])
            C[2] = max(C[2], 6)
            p, t, r = (math.radians(v) for v in move[3:])
            right, ahead = right * math.cos(p) - ahead * math.sin(p), ahead * math.cos(p) + right * math.sin(p)
            down, ahead = down * math.cos(t) - ahead * math.sin(t), ahead * math.cos(t) + down * math.sin(t)
            right, down = right * math.cos(r) + down * math.sin(r), down * math.cos(r) - right * math.sin(r)
        return View(C, right, down, ahead, W, H, F, self.barrel)

    def expose(self, view, N=6, shake=None, moved=None, rng=None, fast=False):
        """The light that reaches the sensor, and how much of every pixel is screen. shake: a smear in pixels, or its x and y. fast: so long a smear that nothing is left of the grid."""
        dev, bare, C, D, W, H, F, m, screen, mirror = self.dev, self.bare, view.C, view.D, view.W, view.H, view.F, self.m, self.screen, self.mirror
        (pw, ph), on_screen, rng, room, mean, lamp, bend, turnby = self.size, view.on_screen, rng or self.rng, self.room, self.mean, self.lamp, self.bend, self.turnby
        if shake is None:
            shake = self.shake * W / 2000
        else:
            shake, turnby, bend = math.hypot(*shake), math.atan2(shake[1], shake[0]), 0
        n = N * N
        t = (np.arange(n) + .5) / n
        psf = .42 * np.sqrt(-2 * np.log(1 - t * .98)) * np.exp(2j * np.pi * rng.permutation(n) * .61803)
        path = rng.permutation(n) / n - .5
        sx, sy = shake * (math.cos(turnby) * path + math.sin(turnby) * bend * (path ** 2 - .08)), shake * (math.sin(turnby) * path - math.cos(turnby) * bend * (path ** 2 - .08))
        dx, dy = (np.arange(n) % N + .5) / N - .5 + psf.real + sx, (np.arange(n) // N + .5) / N - .5 + psf.imag + sy
        order = np.argsort(path)
        seen_at = (lambda X, Y: mirror(X, Y)) if moved is None else (lambda X, Y: mirror(X, Y, moved))

        far_, grid3, flat = float(np.hypot(dx, dy).max()), screen.shape[1] * 3, screen.ravel()
        moire = 0 if fast else self.moire
        full_rgb_weight = F32((1 - moire) * .76 * .84 / 3)

        def strip(y0):
            yy, xx = np.mgrid[y0:min(y0 + 256, H), 0:W].astype(F32) + F32(.5)
            whole_light, whole_cover = np.zeros(xx.shape + (3,), F32), np.zeros(xx.shape, F32)
            (X, Y), (Xx, Yx), (Xy, Yy) = on_screen(xx, yy), on_screen(xx + 1, yy), on_screen(xx, yy + 1)
            Xx, Yx, Xy, Yy, west, east = Xx - X, Yx - Y, Xy - X, Yy - Y, 0, W          # how a pixel to the right and one down move the ray
            if not bare:                                                      # only the columns the screen is in; at the horizon steps are huge
                near = far_ * (np.abs(Xx) + np.abs(Xy) + np.abs(Yx) + np.abs(Yy))
                near = (np.abs(X) < dev.w / 2 + near) & (np.abs(Y) < dev.h / 2 + near) & (near < dev.w)
                on = np.flatnonzero(near.any(0))
                if not on.size:
                    return whole_light, whole_cover
                X, west, east = np.where(near, X, F32(1e8)), on[0], on[-1] + 1
            X, Y, Xx, Yx, Xy, Yy = (v[:, west:east] for v in (X, Y, Xx, Yx, Xy, Yy))
            light, cover, u, v, w = np.zeros(X.size * 3, F32), np.zeros(X.shape, F32), *np.empty((3,) + X.shape, F32)
            p, q = F32(3 * pw / dev.w), F32(ph / dev.h)
            u0, ux, uy, v0, vx, vy = X * p + F32(1.5 * pw + 3 * m), Xx * p, Xy * p, Y * q + F32(.5 * ph + m), Yx * q, Yy * q       # u in thirds of a pixel
            for ox, oy in zip(dx.astype(F32), dy.astype(F32)):
                for to, at, right_, down_, end in ((u, u0, ux, uy, grid3), (v, v0, vx, vy, screen.shape[0])):
                    np.multiply(right_, ox, out=to)
                    to += at
                    np.multiply(down_, oy, out=w)
                    to += w
                    np.clip(to, *((-1, end) if not bare else (-1e6, 1e6)), out=to)
                if not bare:
                    inside = (u >= 0) & (u < grid3) & (v >= 0) & (v < ph)
                    cover += inside
                i, j = (u.astype(np.int32), v.astype(np.int32)) if not bare else (np.floor(u).astype(np.int32), np.floor(v).astype(np.int32))      # what lies outside ends up on the edge of a cell, that is off
                u -= i
                u -= F32(.5)
                v -= j
                v -= F32(.5)
                if moire < 1:
                    if bare:
                        hit = slice(None)
                    elif fast:
                        hit = np.flatnonzero((i >= 0) & (i < grid3) & (j >= 0) & (j < ph))
                    else:
                        hit = np.flatnonzero(inside)
                    at = np.clip(j.ravel()[hit], 0, screen.shape[0] - 1).astype(np.intp) * screen.shape[1] + np.clip(i.ravel()[hit] // 3, 0, screen.shape[1] - 1)
                    light.reshape(-1, 3)[hit] += screen.reshape(-1, 3).take(at, 0) * full_rgb_weight
                    if moire == 0:
                        continue
                hit = np.flatnonzero((np.abs(u, out=u) < .38) & (np.abs(v, out=v) < .42))
                i, j = i.ravel()[hit], j.ravel()[hit].astype(np.intp)
                c = i % 3
                if bare:                                                      # but a part of a screen goes on for ever
                    i, j = np.clip(i, c, grid3 - 3 + c), np.clip(j, 0, screen.shape[0] - 1)
                j *= grid3
                j += i
                hit *= 3
                hit += c
                light[hit] += flat[j] if moire == 1 else flat[j] * moire
            light = light.reshape(X.shape + (3,))
            slant = C[2] / np.sqrt((X - C[0]) ** 2 + (Y - C[1]) ** 2 + C[2] ** 2)     # panels dim off their axis
            light *= (3 / (.76 * .84) / n * slant ** 1.3)[..., None]
            cover = cover / n if not bare else cover + 1
            many = 8 if shake < 20 or N < 6 else 18
            if shake > 2:                                                     # the reflection is smeared along with the rest
                seen = sum(seen_at(X + Xx * F32(sx[o]) + Xy * F32(sy[o]), Y + Yx * F32(sx[o]) + Yy * F32(sy[o])) for o in order[np.arange(many) * n // many]) / many
            else:
                seen = seen_at(X, Y)
            if lamp:
                lx, ly, size, tilt, power = lamp
                a, b = (X - lx) * math.cos(tilt) + (Y - ly) * math.sin(tilt), (Y - ly) * math.cos(tilt) - (X - lx) * math.sin(tilt)
                e, soft = box(a, b, size * .85, size * .17, size * .10) / size, .12 if dev.lap else .18
                seen = seen + (power * (.62 * smooth(-e, -soft, soft) + .38 * np.exp(-np.maximum(e, 0) / .22)))[..., None] * np.array([.95, 1, 1.05], F32)
            if self.s.get("flash"):
                r = np.hypot(X - C[0] - .9, Y - C[1]) * 16 / C[2]
                spark = look(self.dust, (X / 34 + .5) % 1 * 1398, (Y / 34 + .5) % 1 * 898)
                seen = seen + (9 * np.exp(-(r / .55) ** 4) + .50 * np.exp(-(r / 1.05) ** 2) + .16 / (1 + (r / 2.2) ** 2))[..., None] + spark * (.55 / (1 + (r / 3.2) ** 2))[..., None]
            whole_light[:, west:east], whole_cover[:, west:east] = light + seen * cover[..., None], cover
            return whole_light, whole_cover
        with ThreadPoolExecutor(min(4, os.cpu_count() or 4)) as pool:
            light, cover = (np.concatenate(v) for v in zip(*pool.map(strip, range(0, H, 256))))
            if not bare and (cover < 1).any():
                # the rest has no fine grid to it, so fewer rays do; what is out of focus is blurred by its distance
                left = np.nonzero(cover < 1)                                  # the screen itself has been done

                def around(at):
                    yy, xx = (v[at:at + 240000] for v in left)
                    body, solid, back, deep = np.zeros((yy.size, 3), F32), np.zeros(yy.size, F32), np.zeros((yy.size, 3), F32), np.full(yy.size, D, F32)
                    x0, y1 = xx.astype(F32), yy.astype(F32)
                    many = 8 if shake < 20 or N < 6 else 24
                    spots = [(i / (many - 1) - .5, .25 + .5 * (i % 2), .25 + .5 * (i // 2 % 2)) for i in range(many)] if shake > 4 else [(0, x, y) for x in (.25, .75) for y in (.25, .75)]
                    if N < 6:
                        spots = spots[::2] if shake > 4 else [(0, .25, .25), (0, .75, .75)]
                    n, rest = len(spots), []
                    for p, ox, oy in spots:
                        x, y = view.rays(x0 + F32(ox + math.cos(turnby) * shake * p), y1 + F32(oy + math.sin(turnby) * shake * p))
                        d = view.ahead + x[..., None] * view.right + y[..., None] * view.down
                        k = np.flatnonzero(dev.close(C, d))
                        if k.size:
                            c, hit = dev.housing(C, d[k], room, mean, seen_at(*on_screen(x0[k] + F32(ox), y1[k] + F32(oy))))
                            body[k] += c * hit[..., None]
                            solid[k] += hit
                        rest.append(d)
                    free = solid < n                                          # and nothing shows behind the housing
                    if free.any():
                        seen = [dev.room(C, d[free], room, mean) for d in rest]
                        back[free], deep[free] = sum(b for b, _ in seen) / n, sum(z for _, z in seen) / n
                    return body / n, solid / n, back, deep
                found = zip(*pool.map(around, range(0, left[0].size, 240000)))
                body, solid, back, deep = (np.full((H, W) + e, v, F32) for e, v in (((3,), 0), ((), 1), ((3,), 0), ((), D)))
                for whole_, a in zip((body, solid, back, deep), found):
                    whole_[left] = np.concatenate(a)
                steps, open_ = [0, 1.5, 3, 6, 12, 24], (1 - solid)[..., None]
                both = np.concatenate([back * open_, open_], 2)

                def soft(q):
                    v = blur(both, q)
                    v[..., :3] /= np.maximum(v[..., 3:], 1e-3)
                    return v[..., :3]
                wide = .36 / 4 * np.abs(deep - D) / deep * F / D * 1.15      # aperture .36 cm across
                some = wide[solid < 1]
                need = [bool(some.size) and some.min() < hi and some.max() > lo for lo, hi in zip(steps, steps[2:] + [1e9])]       # layers nothing is taken from are not made
                layers = [back, *pool.map(lambda q, n: soft(q) if n else back, steps[1:], need)]
                mixed = np.zeros_like(back)
                for i, q in enumerate(steps):
                    lo, hi = steps[max(i - 1, 0)], steps[min(i + 1, 5)]
                    up = np.clip((wide - lo) / max(q - lo, 1e-6), 0, 1) if i else 1
                    mixed += layers[i] * (up * (1 - (np.clip((wide - q) / max(hi - q, 1e-6), 0, 1) if i < 5 else 0)))[..., None]
                light += (body + mixed * open_) * (1 - cover)[..., None]
        if not bare or self.s.get("flash"):
            small = light.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
            spill = sum(blur(small, q * W / 2000 / 4) * v for q, v in ((11, .035), (45, .030), (150, .022)))
            light = light * .913 + np.repeat(np.repeat(spill, 4, 0), 4, 1)       # stray light in a smudged lens
        return light, cover

    def balance(self, view, light, cover):
        """The white balance, set by the screen."""
        yy, xx = np.mgrid[0:view.H:4, 0:view.W:4].astype(F32)
        X, Y = view.on_screen(xx + F32(.5), yy + F32(.5))
        (pw, ph), on = self.size, cover[::4, ::4] > .99
        if not on.any():
            return np.ones(3, F32)
        u, v = np.clip((X / self.dev.w + .5) * pw + self.m, 0, self.screen.shape[1] - 1), np.clip((Y / self.dev.h + .5) * ph + self.m, 0, self.screen.shape[0] - 1)
        seen, lit, fix = self.screen[v.astype(np.int32), u.astype(np.int32)][on].mean(0), filled(light * self.gain)[::4, ::4][on], np.ones(3, F32)
        for _ in range(4):
            cast = np.maximum(srgb(lit * fix).mean(0) ** 2.2 / (seen + .02), 1e-6)
            fix = fix * np.clip(cast[1] / cast, .8, 1.25)
        return np.asarray(fix, F32)


def thumb(rng):
    """A thumb over the corner of the lens. Returns what puts it there, the same way in every frame."""
    way, inn, fat, soft, low = rng.uniform(.35, 1.1), rng.uniform(.10, .16), rng.uniform(.065, .085), rng.uniform(.008, .014), rng.uniform(-.06, .03)

    def put(light, lit):
        H, W = light.shape[:2]
        y, x = np.mgrid[0:H, 0:W].astype(F32) / max(W, H)
        fx, fy = x - W / max(W, H) - .06, y - H / max(W, H) - low
        q = np.clip(-(fx * math.cos(way) + fy * math.sin(way)) / inn, 0, 1)
        e = np.hypot(fx + inn * q * math.cos(way), fy + inn * q * math.sin(way)) - fat * (1 - .16 * q * q)
        tip = 1 / (1 + np.exp(np.clip(e / soft, -30, 30)))[..., None]
        return light * (1 - tip) + tip * np.array([.42, .20, .13], F32) * (.45 + np.clip(-e / .075, 0, 1) + 3 * np.clip(-fy, -.05, .15))[..., None] * lit * 2
    return put


def filled(light, noise=None):
    """One colour per photosite, noise, then the missing two are filled in and the highlights roll off."""
    H, W = light.shape[:2]
    red, blue = np.zeros((H, W), F32), np.zeros((H, W), F32)
    red[0::2, 0::2] = blue[1::2, 1::2] = 1
    raw = light[..., 1].copy()
    raw[0::2, 0::2], raw[1::2, 1::2] = light[0::2, 0::2, 0], light[1::2, 1::2, 2]
    raw = np.clip(raw, 0, 1.15)
    if noise:
        raw += noise(raw)

    def spread(a):
        a = np.pad(a, 1, mode="reflect")
        a = a[:-2] + 2 * a[1:-1] + a[2:]
        return a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]
    rgb = np.clip(np.stack([spread(raw * a) / spread(a) for a in (red, 1 - red - blue, blue)], 2), 0, None)
    return np.where(rgb > .85, .85 + .15 * (1 - np.exp(-(rgb - .85) / .15)), rgb)


def develop(light, rng, gain, fix, s):
    """From light on the sensor to a picture."""
    H, W = light.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    x, y = (xx - W / 2) / max(W, H), (yy - H / 2) / max(W, H)
    light = light * gain * (1 - .55 * (x * x + y * y))[..., None]
    light += s.get("veil", 0)
    grain = s.get("grain", 1)
    rgb = filled(light, lambda raw: rng.standard_normal(raw.shape, F32) * np.sqrt(raw * .0007 * gain * grain + .000014 * gain * gain * grain ** 2))
    del light, x, y
    rgb = rgb * fix
    grey = rgb @ np.array([.3, .59, .11], F32)
    calm = (.65 * (1 - smooth(blur(grey, 2.5), .02, .10)))[..., None]
    tint = rgb - grey[..., None]
    rgb = grey[..., None] + tint * (1 - calm) + blur(tint, .95) * calm
    v = srgb(rgb)
    v = np.clip(v + .12 * v * (1 - v) * (2 * v - .9), 0, 1)                   # phones like contrast, and colour
    if s.get("swap"):                                                         # red and blue the wrong way round, and far too much of both
        v = np.clip(v[..., ::-1] * np.array([1.5, .92, .55], F32), 0, 1)
        v = v * v * (3 - 2 * v)
    grey = v.mean(2, keepdims=True)
    v = np.clip(grey + (v - grey) * (1.5 if s.get("swap") else 1.06), 0, 1)
    return Image.fromarray((v * 255 + .5).astype(np.uint8)).filter(ImageFilter.UnsharpMask(1.2, 30, 2))


class Flat:
    """A photo of something that is not a screen: a bowl of water, a sheet of paper."""

    def __init__(self, image, style, seed):
        self.style, self.s, self.rng, self.bare = style, STYLES[style], np.random.default_rng(seed), True
        self.light = bowl(linear(opaque(image)), self.rng) if style == "水碗" else sketch(opaque(image), self.rng)
        self.gain, self.fix = 1., np.array([self.rng.uniform(.95, 1.03), 1, self.rng.uniform(.97, 1.05)], F32)


PERKS = {"爆炸光能": "闪光灯", "永动不歇": "手抖", "致盲榴弹": "过曝", "创世": "手抄", "弹跳弹药": "水碗", "转向": "横着拍", "毒性过载": "串色", "黑暗后裔": "太暗",
         "空中袭击": "举高", "速射瞄准": "红点镜", "狭窄视野": "凑近", "稳健之手": "指屏幕", "金中藏弹": "相机界面", "测距仪": "站远", "心无旁骛": "瞄准镜"}


def way(name):
    """The name of a style, or what it is called in the other game, or 随机."""
    name = PERKS.get(name, name)
    if name in STYLES or name == "随机":
        return name
    raise argparse.ArgumentTypeError("没有 %s。可以用：%s、随机" % (name, "、".join(STYLES)))


EFFECTS = {
    "moire": (0, 100, "摩尔纹强度，0 为全色采样，100 为原有彩纹"),
    "roll": (-45, 45, "旋转角度（度），正数逆时针"),
    "yaw": (-30, 30, "左右侧拍角度（度）"),
    "pitch": (-30, 30, "上下俯仰角度（度）"),
    "blur": (0, 100, "手抖模糊强度，0 关闭手抖模糊"),
    "reflection": (0, 100, "屏幕倒影强度，0 关闭，100 为原有强度"),
    "quality": (1, 100, "照片 JPEG 质量（整数），默认 88"),
}


def validate_effects(effects):
    if not isinstance(effects, dict):
        raise ValueError("effects 必须是 JSON 对象")
    checked = {}
    for name, value in effects.items():
        if name not in EFFECTS:
            raise ValueError("未知效果参数：%s" % name)
        lower, upper, _ = EFFECTS[name]
        if type(value) not in (int, float) or not lower <= value <= upper:
            raise ValueError("%s 必须是 %d 到 %d 之间的数字" % (name, lower, upper))
        if name == "quality":
            if int(value) != value:
                raise ValueError("quality 必须是整数")
            value = int(value)
        checked[name] = value
    return checked


def load_preset(path):
    preset = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(preset, dict) or preset.keys() != {"version", "style", "effects"}:
        raise ValueError("预设必须且只能包含 version、style、effects")
    if type(preset["version"]) is not int or preset["version"] != 1:
        raise ValueError("预设版本应为 1")
    style = preset["style"]
    if not isinstance(style, str):
        raise ValueError("style 必须是手法名称")
    try:
        style = way(style)
    except argparse.ArgumentTypeError as error:
        raise ValueError("当前版本不支持手法“%s”，请将预设中的 style 换成可用手法，例如“稳拍”" % style) from error
    return style, validate_effects(preset["effects"])


def save_preset(path, style, effects):
    preset = dict(version=1, style=way(style), effects=validate_effects(effects))
    data = json.dumps(preset, ensure_ascii=False, indent=2) + "\n"
    return save_data(data.encode("utf-8"), path)


def finish(photo, sc):
    """What happens to a picture after it has been taken."""
    rng = np.random.default_rng(sc.late)
    if max(photo.size) < 1000:
        k = 1000 / max(photo.size)
        photo = photo.resize((max(1, round(photo.width * k)), max(1, round(photo.height * k))), Image.BICUBIC)
    if sc.s.get("finger"):
        photo, sc.edge = caption(photo, rng, sc.edge)
    if sc.s.get("app"):
        photo = camera_app(photo, rng)
    return photo


def held(light, view, sc, put=None, away=0.):
    """What is between the screen and the lens. away: how far the pointing hand still is, in widths of the photo."""
    rng = np.random.default_rng(sc.late)
    if sc.s.get("finger") and away < .9:
        u, v = sc.point
        x, y = view.pixel([(u - .5) * sc.dev.w, (v - .5) * sc.dev.h, 0])
        left = rng.random() < .25
        x, y = x + view.W / 2 + away * view.W * (-.8 if left else .8), y + view.H / 2 + away * view.W
        if -.4 < x / view.W < 1.5 and -.4 < y / view.H < 1.5:
            light = finger(light, rng, (x, y), sc.mean, sc.room, view.F / view.D, left)
    if sc.s.get("sight"):
        light = sight(light, rng, sc.style, sc.room, sc.gain)
    return put(light, sc.room.mean() + .3 * sc.mean.mean()) if put else light


def shoot(image, style="稳拍", device=None, tip=False, seed=None, whole=None, me=None, effects=None):
    """image: a PIL picture of the screen, or of part of it. me: what portrait() made of who is to be mirrored in it. Returns the photo and the scene it was taken of, for film()."""
    effects = validate_effects({} if effects is None else effects)
    if STYLES[style].get("flat"):
        sc = Flat(image, style, seed)
    else:
        sc = Scene(image, style, device, seed, whole, me, effects)
    sc.quality = effects.get("quality", 88)
    sc.late, sc.tip, sc.edge = int(sc.rng.integers(1 << 30)), thumb(sc.rng) if tip else None, None
    if sc.s.get("flat"):
        light = sc.tip(sc.light, .4) if tip else sc.light
    else:
        sc.point, v = point_at(sc.screen[sc.m:sc.m + sc.size[1], sc.m:sc.m + sc.size[0]], sc.rng), sc.view()
        sc.rays = int(sc.rng.integers(1 << 30))
        sc.many = 12 if sc.shake * v.W / 2000 > 8 else 6                      # a long smear needs more rays
        light, cover = sc.expose(v, sc.many, rng=np.random.default_rng(sc.rays))
        sc.fix = sc.balance(v, light, cover) * sc.warm
        light = held(light, v, sc, sc.tip)
    return finish(develop(light, sc.rng, sc.gain, sc.fix, sc.s), sc), sc


# ---- a second and a half on either side ----

LONG, STILL, FPS = 3., 1.5, 24


class Grip:
    """How the phone moves: up from the desk, a while of holding it as still as one can, and down again."""

    def __init__(self, rng, reach, D=35.):
        self.wave = [(rng.normal(0, 1, 6), rng.uniform(.5, 1.6, 6) * f, rng.uniform(0, 7, 6), k) for f, k in ((1, 1), (3.2, .42), (8, .10))]
        self.side, self.reach = rng.choice([-1, 1]), reach
        self.much = np.array([.16, .16, .22, .22, .22, .35]) * ([min(1, D / 35)] * 3 + [min(1, D / 16)] * 3)       # close up one takes more care
        self.up, self.off = rng.uniform(.62, .85), rng.uniform(2.25, 2.45)
        self.rest = self.tremble(STILL)

    def tremble(self, t):
        return sum(a * np.sin(2 * math.pi * f * t + p) * k for a, f, p, k in self.wave)

    def low(self, t):
        """How far down the phone still is, or is again."""
        a, b = np.clip(1 - t / self.up, 0, 1), np.clip((t - self.off) / (LONG - self.off), 0, 1)
        return a * a * (3 - 2 * a) + .8 * b ** 2.2

    def __call__(self, t):
        q, k = self.low(t), self.reach
        x, y, z, p, tilt, r = (self.tremble(t) - self.rest) * self.much
        return x + 2.5 * self.side * q * k, y + 9 * q * k, z + 5 * q * k, p + 5 * self.side * q * k, tilt + 34 * q * k, r + 13 * self.side * q * k


def film(sc, size=1280):
    """The frames of a clip round the photo that has just been taken."""
    hand, h, seeds = (Grip(sc.rng, .2) if sc.s.get("flat") else Grip(sc.rng, .3 if sc.bare else 1, sc.D)), 1 / 60, sc.rng.integers(1 << 30, size=round(LONG * FPS))
    flat = sc.s.get("flat")
    if flat:
        k = size / max(sc.light.shape)
        W, H = (int(v * k) // 4 * 4 for v in (sc.light.shape[1], sc.light.shape[0]))
        page = scaled(sc.light, W, H, Image.BOX)
        yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    else:
        sc.view(size)                                                         # settles how many pixels the screen has

    def still_life(m, smear):
        """The flat picture from where the phone is now; past its edge it goes on as in a mirror."""
        a, z = math.radians(m[5]), 1 + m[2] / 40
        out = 0
        for q in np.linspace(-.5, .5, 9 if np.hypot(*smear) > 1.5 else 1):
            x, y = (xx - W / 2) * F32(z), (yy - H / 2) * F32(z)
            u = x * F32(math.cos(a)) - y * F32(math.sin(a)) + F32(W / 2 + (math.radians(m[3]) * .8 + m[0] / 60) * max(W, H) + smear[0] * q)
            v = x * F32(math.sin(a)) + y * F32(math.cos(a)) + F32(H / 2 + (math.radians(m[4]) * .8 + m[1] / 60) * max(W, H) + smear[1] * q)
            out = out + look(page, (W - 1) - np.abs((W - 1) - np.abs(u)), (H - 1) - np.abs((H - 1) - np.abs(v)))
        return out / (9 if np.hypot(*smear) > 1.5 else 1)

    def frame(i):
        while SHOOTING:
            time.sleep(.05)
        t, rng = i / FPS, np.random.default_rng(seeds[i])
        if flat:
            a, b = hand(t - h), hand(t + h)
            smear = np.array([math.radians(b[3] - a[3]), math.radians(b[4] - a[4])]) * .8 * max(W, H) + np.array([b[0] - a[0], b[1] - a[1]]) / 60 * max(W, H)
            light, wide = still_life(hand(t), np.clip(smear * .8, -70, 70)), W
        else:
            v, p = sc.view(size, hand(t)), sc.aim
            smear = sc.view(size, hand(t + h)).pixel(p) - sc.view(size, hand(t - h)).pixel(p)
            fast = float(smooth(np.hypot(*smear), 1.5, 14) * smooth(hand.low(t), 0, .03))            # on its way up or down the bands go
            own, smear = sc.shake * v.W / 2000 * np.array([math.cos(sc.turnby), math.sin(sc.turnby)]), np.clip(smear * .8, -70, 70)
            smear, light = smear + own * (1 if smear @ own >= 0 else -1), 0
            for part, long in ((1 - fast, False), (fast, True)):               # with the rays of the photo, or the bands would flicker
                if part > .01:
                    light = light + part * sc.expose(v, 5 if long else sc.many, smear if long else None, hand(t)[:2], np.random.default_rng(sc.rays), long)[0]
            wide = v.W
        blurry = 9 * hand.low(t) + 5 * math.exp(-((t - hand.up - .16) / .13) ** 2) + 2.2 * math.exp(-((t - hand.up - .42) / .07) ** 2)      # it hunts for focus
        if blurry > .4:
            light = blur(light, blurry * wide / 1280)
        if flat:
            light = sc.tip(light, .4) if sc.tip else light
        else:                                                                 # the finger comes in, taps on the glass and goes
            light = held(light, v, sc, sc.tip, float(1 - smooth(t, hand.up + .1, STILL - .2) + smooth(t, STILL + .3, hand.off + .3)) + .012 * abs(math.sin((t - STILL) * 11)) * (abs(t - STILL) < .29))
        wrong = 1 + (.4 if sc.bare else 1.5) * math.exp(-max(t - hand.up * .7, 0) / .16)             # and for the exposure
        return finish(develop(light, rng, sc.gain * wrong, sc.fix, sc.s), sc)
    with ThreadPoolExecutor(6) as pool:
        yield from pool.map(frame, range(len(seeds)))


# ---- the live photo ----

def atom(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I4s", len(body) + 8, kind) + body


def full(kind, *parts):
    return atom(kind, bytes(4), *parts)                                       # version and flags


def atoms(data, at=0, end=None):
    """(kind, start, end) of every atom in there."""
    end = len(data) if end is None else end
    while at + 8 <= end:
        n, kind = struct.unpack_from(">I4s", data, at)
        n = struct.unpack_from(">Q", data, at + 8)[0] if n == 1 else n or end - at
        if n < 8 or at + n > end:
            raise RuntimeError("实况视频的结构不对")
        yield kind, at, at + n
        at += n


def track(n, kind, scale, long, total, entry, head, times, sizes, places, per=1, wide=0, high=0, wait=0):
    """One trak. long is in units of scale, total and wait in that of the movie."""
    edits = [(wait, -1)] * (wait > 0) + [(total, 0)]
    table = atom(b"stbl", full(b"stsd", struct.pack(">I", 1), entry), full(b"stts", struct.pack(">3I", 1, *times)), full(b"stsc", struct.pack(">4I", 1, 1, per, 1)),
                 full(b"stsz", struct.pack(">2I", sizes if isinstance(sizes, int) else 0, times[0]), b"" if isinstance(sizes, int) else struct.pack(">%dI" % len(sizes), *sizes)),
                 full(b"stco", struct.pack(">I%dI" % len(places), len(places), *places)))
    return atom(b"trak", atom(b"tkhd", struct.pack(">I5I8x4H", 15, 0, 0, n, 0, wait + total, 0, 0, 256 * (kind == b"soun"), 0), MATRIX, struct.pack(">2I", wide << 16, high << 16)),
                atom(b"edts", full(b"elst", struct.pack(">I", len(edits)), *(struct.pack(">Iii", d, t, 65536) for d, t in edits))),
                atom(b"mdia", full(b"mdhd", struct.pack(">4I2H", 0, 0, scale, long, 0x55C4, 0)), full(b"hdlr", b"mhlr", kind, bytes(13)),
                     atom(b"minf", head, full(b"hdlr", b"dhlrurl ", bytes(13)), atom(b"dinf", full(b"dref", struct.pack(">I", 1), atom(b"url ", b"\0\0\0\1"))), table)))


def draft(frames, fps, sound, f):
    """The clip as plain QuickTime, every frame a JPEG and the sound as it is, for a real encoder to read. Returns how many frames."""
    f.write(atom(b"ftyp", b"qt  \0\0\2\0qt  ") + struct.pack(">I4s", 8, b"mdat"))
    start, places, sizes, size = f.tell(), [], [], None
    for im in frames:
        if size is None:
            size = im.width & ~1, im.height & ~1                              # 4:2:0 wants even sides
        im = im.convert("RGB")
        if im.size != size:
            im = im.crop((0, 0) + size)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=95, subsampling=0)
        places.append(f.tell())
        sizes.append(len(b.getvalue()))
        f.write(b.getvalue())
    n = len(sizes)
    if not n:
        raise ValueError("no frames")
    (w, h), total, tick = size, round(600 * n / fps), round(fps * 1000)
    video = atom(b"jpeg", struct.pack(">6xH16x2H3IH", 1, w, h, 72 << 16, 72 << 16, 0, 1), b"\x04JPEG".ljust(32, b"\0"), struct.pack(">Hh", 24, -1),
                 atom(b"colr", b"nclc", struct.pack(">3H", 1, 1, 6)))         # really sRGB; avconvert would bend it to the curve of television
    tracks = [track(1, b"vide", tick, n * 1000, total, video, full(b"vmhd", bytes(8)), (n, 1000), sizes, places, 1, w, h)]
    if sound is not None:
        pcm = np.zeros(round(n / fps * RATE), "<i2")
        s = (np.clip(np.nan_to_num(sound[:len(pcm)]), -1, 1) * 32767).round()
        pcm[:len(s)] = s
        at, m = f.tell(), len(pcm)
        f.write(pcm.tobytes())
        tracks.append(track(2, b"soun", RATE, m, total, atom(b"sowt", struct.pack(">6xH8x2H4xI", 1, 1, 16, RATE << 16)), full(b"smhd", bytes(4)), (m, 1), 2, [at], m))
    end = f.tell()
    f.write(atom(b"moov", full(b"mvhd", struct.pack(">5IH10x", 0, 0, 600, total, 65536, 256), MATRIX, bytes(24), struct.pack(">I", 3)), *tracks))
    f.seek(start - 8)
    f.write(struct.pack(">I", end - start + 8))
    return n


def encoders(raw="", out=""):
    """What macOS brings along, or else ffmpeg."""
    ff, tries = shutil.which("ffmpeg"), []
    if os.path.exists("/usr/bin/avconvert"):
        tries.append(["/usr/bin/avconvert", "-s", raw, "-o", out, "-p", "PresetHighestQuality", "--replace"])
    for codec in (["libx264", "-crf", "20", "-preset", "medium"], ["h264_videotoolbox", "-b:v", "16M"], ["h264_mf", "-b:v", "16M"], ["libopenh264", "-b:v", "16M"]) if ff else ():
        tries.append([ff, "-v", "error", "-nostdin", "-y", "-i", raw, "-vf", "scale=in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+bicubic,format=yuv420p",
                      "-c:v"] + codec + ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-c:a", "aac", "-b:a", "128k", out])
    return tries


def encode(raw, out):
    """H.264 and AAC. The encoder is left alone by Ctrl+C."""
    for t in encoders(raw, out):
        try:
            p = subprocess.Popen(t, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        except OSError:
            continue
        RUNNING.append(p)
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            pass
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            RUNNING.remove(p)
        if p.returncode == 0 and os.path.exists(out) and os.path.getsize(out):
            return
    raise RuntimeError("视频没压成")


def tag_clip(path, name, still):
    """Give the clip its name, and a track with one mark where the still was taken."""
    with open(path, "r+b") as f:
        data = f.read()
        top = {k: (a, b) for k, a, b in atoms(data)}
        a, b = top[b"moov"]
        moov = data[a:b].replace(b"nclc\0\1\0\1", b"nclc\0\1\0\x0d")       # the pixels are sRGB after all: the clip looks like the still
        inside = [(k, moov[x:y]) for k, x, y in atoms(moov, 8)]
        mvhd = bytearray(dict(inside)[b"mvhd"])
        scale, n = struct.unpack_from(">I", mvhd, 28 if mvhd[8] else 20)[0], struct.unpack_from(">I", mvhd, len(mvhd) - 4)[0]
        struct.pack_into(">I", mvhd, len(mvhd) - 4, n + 1)
        if b == len(data):
            f.seek(a)
        else:
            f.seek(a + 4)                                                     # the old index stays as a hole, so nothing moves
            f.write(b"free")
            f.seek(0, 2)
        f.write(atom(b"mdat", b"\0\0\0\x09\0\0\0\1\xff"))
        key = b"com.apple.quicktime.still-image-time"
        entry = atom(b"mebx", struct.pack(">6xH", 1), atom(b"keys", atom(b"\0\0\0\1", atom(b"keyd", b"mdta", key), atom(b"dtyp", struct.pack(">2I", 0, 65)))))
        gmin = atom(b"gmhd", atom(b"gmin", bytes(4), struct.pack(">4H4x", 64, 32768, 32768, 32768)))
        mark = track(n, b"meta", 600, 1, max(1, scale // 600), entry, gmin, (1, 1), 9, [f.tell() - 9], wait=round(still * scale))
        key = b"com.apple.quicktime.content.identifier"
        meta = atom(b"meta", atom(b"hdlr", bytes(8), b"mdta", bytes(14)), atom(b"keys", struct.pack(">2I", 0, 1), atom(b"mdta", key)),
                    atom(b"ilst", atom(b"\0\0\0\1", atom(b"data", struct.pack(">2I", 1, 0), name))))
        f.write(atom(b"moov", bytes(mvhd), *([d for k, d in inside if k not in (b"mvhd", b"meta", b"udta")] + [mark, meta])))
        f.truncate()


def tag_still(photo, name):
    """The same name in the JPEG, in a maker note as iPhones write it. photo has no EXIF yet."""
    note = b"Apple iOS\0\0\1MM" + struct.pack(">3H2I", 1, 17, 2, len(name) + 1, 32) + bytes(4) + name + b"\0"
    exif = b"Exif\0\0MM\0*" + struct.pack(">IH2H3I", 8, 1, 0x8769, 4, 1, 26, 0) + struct.pack(">3H3I", 1, 0x927C, 7, len(note), 44, 0) + note
    return photo[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + photo[2:]


LITTER, RUNNING, SHOOTING = [], [], []                                        # folders and encoders to clear away when there is no time to finish; photos being taken, which go first


def live(photo, frames, fps, still, sound, path):
    """photo: JPEG bytes without EXIF, frames: pictures of one size, still: seconds into them, sound: mono at 44100 or None, path: of the JPEG, saved already; the clip goes beside it. Returns the path of the clip."""
    name, path = str(uuid.uuid4()).upper().encode(), Path(path)
    with tempfile.TemporaryDirectory() as tmp:
        LITTER.append(tmp)
        raw, clip = os.path.join(tmp, "raw.mov"), os.path.join(tmp, "clip.mov")
        with open(raw, "wb") as f:
            count = draft(frames, fps, sound, f)
        encode(raw, clip)
        tag_clip(clip, name, min(max(still, 0), (count - 1) / fps))
        mov, ours = path.with_suffix(".mov"), []
        try:
            mov.open("xb").close()                                            # never over somebody else's
            ours.append(mov)
            for p, data in ((mov, Path(clip).read_bytes()), (path, tag_still(photo, name))):
                ours.append(p.with_name(".%s.%d" % (p.name, os.getpid())))
                ours[-1].write_bytes(data)
            ours[1].replace(mov)
            ours[2].replace(path)
        except BaseException:
            for f in ours:
                if f.exists():
                    f.unlink()
            raise
    return mov


# ---- what the phone hears ----

def hiss(rng, n, lo, hi, tilt=0):
    """Noise between two frequencies, falling by tilt dB an octave, rms 1."""
    f = np.fft.rfftfreq(n, 1 / RATE) + 1
    a = np.fft.irfft(np.fft.rfft(rng.normal(0, 1, n)) * f ** (-tilt / 6.02) / np.sqrt((1 + (lo / f) ** 4) * (1 + (f / hi) ** 6)), n)
    return a / a.std()


def knock(rng, tones, ring, grit, lo=700, hi=9000):
    """Something small and hard being struck: a few damped tones and a bit of noise."""
    t = np.arange(int(RATE * .12)) / RATE
    a = grit * hiss(rng, len(t), lo, hi) * np.exp(-t / (ring * .7))
    for f in tones:
        a += rng.uniform(.15, .5) * np.sin(2 * np.pi * f * rng.uniform(.96, 1.04) * t + rng.uniform(0, 6.3)) * np.exp(-t * (f / 2500) ** .5 / (ring * rng.uniform(.6, 1.3)))
    a *= np.minimum(1, t / .0004) * np.minimum(1, (t[-1] - t) / .02)
    return a / np.abs(a).max()


def sound(rng, seconds, still):
    """A quiet room, the phone taken up and put down, the shutter in between. float32 mono at 44100."""
    n = int(round(seconds * RATE))
    t = np.arange(n) / RATE
    dry = np.zeros(n + RATE)

    def put(a, at, gain):
        i = int(at * RATE)
        if 0 <= i < n:
            dry[i:i + len(a)] += gain * a[:len(dry) - i]
    # cloth and fingers: short strokes, dense while the phone moves, a few while it is held
    for a, b, rate, gain in ((-.1, still - .75, 13, .020), (still - .75, still + .7, 2.5, .005), (still + .7, seconds, 14, .024)):
        for at in rng.uniform(a, b, rng.poisson(max(0, b - a) * rate)) if b > a else ():
            m = int(RATE * rng.uniform(.03, .16))
            x = np.linspace(0, 1, m)
            grain = np.abs(np.interp(np.arange(m), np.arange(0, m + 90, 90), rng.normal(0, 1, len(np.arange(0, m + 90, 90)))))
            put(hiss(rng, m, rng.uniform(250, 900), rng.uniform(2200, 6500), 3) * grain * x ** .6 * (1 - x) ** 1.4 * 1.5, max(0, at), gain * rng.lognormal(0, .5))
    for at in (rng.uniform(.05, .3), still + rng.uniform(.8, 1.1)):               # a grip changing on the case
        put(knock(rng, (110, 190, 420), .016, .25, 100, 1500), at, rng.uniform(.03, .06))
    # the shutter: mirror and first curtain, then the second curtain and the mirror coming back
    gain, gap = rng.uniform(.26, .34), rng.uniform(.075, .095)
    put(knock(rng, (820, 1750, 2900, 4300), .007, .9), still, gain * .8)
    put(knock(rng, (1500, 3600, 5200), .004, .8), still + .013, gain * .35)
    m = int(gap * RATE)
    put(hiss(rng, m, 1500, 6000) * np.sin(np.linspace(0, np.pi, m)) ** 2, still + .015, gain * .035)
    put(knock(rng, (950, 2100, 3300, 5100, 6800), .011, 1.3, 900, 11000), still + gap, gain)
    put(knock(rng, (420, 1300, 2600), .010, .5), still + gap + .021, gain * .4)
    if rng.random() < .6:                                                     # somebody's mouse
        at = rng.choice([rng.uniform(.15, max(.2, still - .45)), rng.uniform(still + .45, max(still + .5, seconds - .3))])
        for d, v in ((0, 1), (rng.uniform(.07, .12), .6)):
            put(knock(rng, (1900, 3100, 4700), .0035, .6, 1200), at + d, v * rng.uniform(.05, .08))
    tail = rng.normal(0, 1, int(RATE * .3)) * np.exp(-np.arange(int(RATE * .3)) / RATE / .055)      # a small furnished room
    tail[:int(RATE * .004)] = 0
    size = 2 ** math.ceil(math.log2(len(dry) + len(tail)))
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(tail / np.sqrt((tail ** 2).sum()), size), size)[:n]
    f0 = rng.uniform(95, 130)                                                 # the computer's fan
    wow = np.cumsum(1 + .004 * np.interp(t, np.arange(0, seconds + 1, .25), rng.normal(0, 1, len(np.arange(0, seconds + 1, .25))))) / RATE
    fan = sum(a * np.sin(2 * np.pi * f0 * k * wow + rng.uniform(0, 6.3)) for k, a in ((1, .5), (2, .8), (3, .35), (5, .3), (7, .2)))
    room = .0016 * hiss(rng, n, 120, 900, 3) + .0006 * hiss(rng, n, 400, 12000) + .0007 * fan
    out = np.tanh((dry[:n] + .38 * wet + room) * 1.1) / 1.1
    return (out * np.minimum(1, np.minimum(t, seconds - t) / .01)).astype(F32)


# ---- taking the screenshot, and handing over the photo ----

MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"


def under_mouse(cg):
    """screencapture's option for the display the mouse is on."""
    class Rect(ctypes.Structure):
        _fields_ = [(n, ctypes.c_double) for n in "xywh"]

    class Point(ctypes.Structure):
        _fields_ = [(n, ctypes.c_double) for n in "xy"]
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGEventCreate.restype, cg.CGEventCreate.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    cg.CGEventGetLocation.restype, cg.CGEventGetLocation.argtypes = Point, [ctypes.c_void_p]
    cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = Rect, [ctypes.c_uint32]
    cg.CGGetDisplaysWithPoint.argtypes = [Point, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    event, found, n = cg.CGEventCreate(None), ctypes.c_uint32(), ctypes.c_uint32()
    if not event:
        return ["-m"]
    where = cg.CGEventGetLocation(event)
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease(event)
    if cg.CGGetDisplaysWithPoint(where, 1, ctypes.byref(found), ctypes.byref(n)) or not n.value or found.value == cg.CGMainDisplayID():
        return ["-m"]
    b = cg.CGDisplayBounds(found)
    return ["-R%d,%d,%d,%d" % (b.x, b.y, b.w, b.h)]


def grab(area):
    """A picture of the screen, or None if the user backed out."""
    if MAC:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = cg.CGRequestScreenCaptureAccess.restype = ctypes.c_bool
        if not cg.CGPreflightScreenCaptureAccess():
            cg.CGRequestScreenCaptureAccess()
            raise RuntimeError("没有录屏权限。到“系统设置 → 隐私与安全性 → 录屏与系统录音”里允许你用的终端，再重开终端")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "s.png")
            subprocess.run(["screencapture", *(["-i", "-o"] if area else ["-C", *under_mouse(cg)]), str(f)], check=False)
            if not f.exists():
                return None
            with Image.open(f) as im:
                im.load()
                return im
    if not WINDOWS:
        raise RuntimeError("Linux 上请先截好图，再运行 gufa.py 图片")
    from ctypes import wintypes
    u = ctypes.windll.user32
    if not area:
        class Info(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("all", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]
        at, info = wintypes.POINT(), Info(ctypes.sizeof(Info))
        u.MonitorFromPoint.restype, u.MonitorFromPoint.argtypes = ctypes.c_void_p, [wintypes.POINT, wintypes.DWORD]
        u.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
        if u.GetCursorPos(ctypes.byref(at)) and u.GetMonitorInfoW(u.MonitorFromPoint(at, 2), ctypes.byref(info)):
            b = info.all
            return ImageGrab.grab((b.left, b.top, b.right, b.bottom), all_screens=True)
        return ImageGrab.grab()
    count = u.GetClipboardSequenceNumber
    before = count()
    subprocess.run(["explorer.exe", "ms-screenclip:"], check=False)          # the system's own selection, it ends up on the clipboard
    for _ in range(150):
        time.sleep(.2)
        if count() != before:
            before = count()
            time.sleep(.2)
            try:
                im = ImageGrab.grabclipboard()
            except OSError:                                                   # still being written
                before = None
                continue
            if isinstance(im, Image.Image):                                   # anything else is some other program's
                return im
    raise RuntimeError("30 秒没等到截图")


def copy(photo, path):
    if MAC:
        with tempfile.TemporaryDirectory() as d:
            LITTER.append(d)
            photo.save(Path(d, "p.tiff"))
            subprocess.run(["osascript", "-e", COPY, str(path), str(Path(d, "p.tiff"))], check=True, timeout=20, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif WINDOWS:
        f = io.BytesIO()
        photo.save(f, "BMP")
        dib = f.getvalue()[14:]
        k, u = ctypes.windll.kernel32, ctypes.windll.user32
        k.GlobalAlloc.restype = k.GlobalLock.restype = ctypes.c_void_p
        k.GlobalAlloc.argtypes, k.GlobalLock.argtypes, k.GlobalUnlock.argtypes = [ctypes.c_uint, ctypes.c_size_t], [ctypes.c_void_p], [ctypes.c_void_p]
        u.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        k.GlobalFree.argtypes = [ctypes.c_void_p]
        u.CreateWindowExW.restype = u.SetClipboardData.restype = ctypes.c_void_p
        u.CreateWindowExW.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint] + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
        u.OpenClipboard.argtypes = u.DestroyWindow.argtypes = [ctypes.c_void_p]
        k.GlobalFree.restype = ctypes.c_void_p
        h = k.GlobalAlloc(2, len(dib))                                       # have the picture ready before emptying the clipboard
        at = h and k.GlobalLock(h)
        if not at:
            k.GlobalFree(h)
            raise RuntimeError("内存不够")
        ctypes.memmove(at, dib, len(dib))
        k.GlobalUnlock(h)
        owner = u.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0, None, None, None, None)     # the clipboard wants an owner
        try:
            for _ in range(20):
                if owner and u.OpenClipboard(owner):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("剪贴板被别的程序占着")
            try:
                if u.EmptyClipboard() and u.SetClipboardData(8, h):
                    h = None                                                 # it belongs to the system now
                else:
                    raise RuntimeError("剪贴板写不进去")
            finally:
                u.CloseClipboard()
        finally:
            if h:
                k.GlobalFree(h)
            if owner:
                u.DestroyWindow(owner)


COPY = """on run {j, t}
set the clipboard to {JPEG picture:(read (POSIX file j) as JPEG picture), TIFF picture:(read (POSIX file t) as TIFF picture)}
end run"""


def save_data(data, path, moving=False):
    """Write it whole or not at all, and never over something that is there already. moving: a clip of the same name will follow. Returns the path."""
    first, n = Path(path), 1
    path = first
    while True:
        try:
            if moving and path.with_suffix(".mov").exists():
                raise FileExistsError
            path.open("xb").close()                                           # the name is ours from here on
            break
        except FileExistsError:
            n += 1
            path = first.with_name("%s %d%s" % (first.stem, n, first.suffix))
    part = path.with_name(".%s.%d" % (path.name, os.getpid()))
    try:
        part.write_bytes(data)
        part.replace(path)
    except BaseException:
        for f in (part, path):
            if f.exists():
                f.unlink()
        raise
    return path


def save(photo, path, moving=False, quality=88):
    return save_data(jpeg(photo, quality), path, moving)


def where(o, name):
    """The path of the photo: what -o says, or name."""
    path = Path(o) if o else Path(name)
    if o and o.endswith(("/", os.sep)) and not path.is_dir():
        raise OSError("没有文件夹 %s" % o)
    if o and path.is_dir():
        path = path / Path(name).name
    elif o:
        path = path.with_suffix(".jpg") if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".mov") else path.with_name(path.name + ".jpg")
    if not os.access(path.parent, os.W_OK):
        raise OSError("存不进 %s" % path.parent)
    return path


def say(words):
    try:
        print(words, flush=True)
    except OSError:                                                           # nobody is reading
        pass


def rinse(photo, sc, path):
    """Put the clip beside a photo that is saved already. Returns the path of the clip, if it came out."""
    if not encoders():
        return say("拍实况要用 ffmpeg，先装一个。这张只存照片")
    say("实况还要冲洗一会儿")
    try:
        return live(jpeg(photo, sc.quality), film(sc), FPS, STILL, sound(sc.rng, LONG, STILL), path)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)                          # what is left to do is leaving
        say("不等实况了，只留照片")
    except Exception as e:                                                    # whatever it is, the photo is there
        say("实况没成（%s），只留照片" % e)


def take(area, options, im=None, later=None):
    """Returns whether there is a photo. im: a screenshot somebody else took. later: does what takes long when there is time."""
    im = im or grab(area)
    if im is None:
        print("没拍", flush=True)
        return False
    folder = Path.home() / "Pictures" / "古法截屏"
    if not options.o:
        folder.mkdir(parents=True, exist_ok=True)
    path = where(options.o, folder / time.strftime("%Y-%m-%d %H.%M.%S.jpg"))
    SHOOTING.append(1)
    try:
        photo, sc = shoot(im, choose(options), options.device, options.thumb, options.seed, not area, options.me,
                          effects=getattr(options, "effects", None))
    finally:
        SHOOTING.pop()
    with tempfile.TemporaryDirectory() as d:                                  # on the clipboard first, a clip takes its time
        LITTER.append(d)
        now = Path(d, "p.jpg")
        now.write_bytes(jpeg(photo, sc.quality))
        try:
            copy(photo, now)
            done = "已复制"
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            done = "没复制成（%s）" % (e if isinstance(e, RuntimeError) else type(e).__name__)
    path = save(photo, path, options.live, sc.quality)
    print("%s  %s  %s" % (sc.style, done, path), flush=True)

    def more():
        clip = rinse(photo, sc, path)
        if clip:
            print("实况好了  %s" % clip, flush=True)
    if options.live:
        (later or (lambda f: f()))(more)
    return True


def choose(options):
    return options.style if options.style != "随机" else str(np.random.default_rng(options.seed).choice(list(STYLES)))


class Darkroom:
    """Clips are made one after the other, while more screenshots may be taken."""

    def __init__(self):
        self.pool, self.jobs = ThreadPoolExecutor(1), []

    def __call__(self, job):
        def work():
            try:
                job()
            except Exception as e:
                print("没存成：%s" % e, flush=True)
        self.jobs = [j for j in self.jobs if not j.done()] + [self.pool.submit(work)]

    def busy(self):
        return any(not j.done() for j in self.jobs)


def tidy():
    for p in list(RUNNING):
        p.kill()
        p.wait()
    for d in LITTER:
        shutil.rmtree(d, ignore_errors=True)


def on_leave(busy, darkroom):
    """Ctrl+C lets the photo in hand be finished; a second one does not wait."""
    def finish():
        busy.acquire()
        darkroom.pool.shutdown()
        os._exit(0)

    def first():
        waiting = busy.locked() or darkroom.busy()
        threading.Thread(target=finish, daemon=True).start()
        if waiting:
            try:
                print("手上的都弄完就收工，再按一次马上走", flush=True)
            except OSError:                                                   # nobody is reading
                pass

    if WINDOWS:
        asked = []

        @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)
        def handler(kind):
            if kind or asked:                                                 # not Ctrl+C, or not the first
                tidy()
                return 0
            asked.append(1)
            first()
            return 1
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)
        return handler
    out, into = os.pipe()                                                     # the main thread may be busy with a photo, so
    os.set_blocking(into, False)                                              # the signal is passed on through a pipe
    signal.signal(signal.SIGINT, lambda *_: None)
    signal.set_wakeup_fd(into, warn_on_full_buffer=False)

    def wait():
        if os.read(out, 1)[0] == signal.SIGINT:                               # or else the terminal was closed
            first()
            os.read(out, 1)
        tidy()
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def mark(path, name):
    """What macOS noted down about a screenshot it saved, or None."""
    get = ctypes.CDLL(None).getxattr
    get.restype = ctypes.c_ssize_t
    get.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
    data = ctypes.create_string_buffer(1024)
    n = get(os.fsencode(path), b"com.apple.metadata:" + name, data, len(data), 0, 0)
    try:
        return plistlib.loads(data.raw[:n]) if n > 0 else None
    except (plistlib.InvalidFileException, ValueError):
        return None


def screenshots():
    """The folder macOS saves its own screenshots in."""
    said = subprocess.run(["defaults", "read", "com.apple.screencapture", "location"], capture_output=True, text=True, check=False)
    folder = Path(said.stdout.strip() or "~/Desktop").expanduser()
    return folder if folder.is_dir() else Path.home() / "Desktop"


def watch(folder, found):
    """Call found(path, area) for every screenshot macOS puts in the folder from now on."""
    since, seen = time.time(), set()
    while True:
        try:
            with os.scandir(folder) as files:
                new = [(f.stat().st_birthtime, f.inode(), f.path) for f in files if f.name[0] != "." and f.is_file()]
        except FileNotFoundError:                                             # one went away as we looked
            new = []
        except OSError as e:
            raise RuntimeError("看不了 %s（%s）。到“系统设置 → 隐私与安全性 → 文件与文件夹”里允许你用的终端" % (folder, e.strerror))
        for born, inode, path in sorted(new):
            if born >= since and not seen & {inode, path} and mark(path, b"kMDItemIsScreenCapture"):
                seen |= {inode, path}                                         # saved again after an edit it is a new file, or renamed, a new path
                time.sleep(.2)                                                # the other marks may still be on their way
                if not path.lower().endswith(".mov"):                         # a recording carries the mark as well
                    found(path, mark(path, b"kMDItemScreenCaptureType") != "display")
        time.sleep(.3)


def listen(act):
    """Windows: call act(1) on Ctrl+Shift+3 and act(2) on Ctrl+Shift+4, for as long as the program runs."""
    from ctypes import wintypes
    u, m, got = ctypes.windll.user32, wintypes.MSG(), 0
    for i, key in ((1, 0x33), (2, 0x34)):
        if u.RegisterHotKey(None, i, 0x4006, key):
            got += 1
        else:
            print("Ctrl+Shift+%d 被别的程序占了" % (i + 2), flush=True)
    if not got:
        sys.exit(1)
    while u.GetMessageW(ctypes.byref(m), None, 0, 0) > 0:
        if m.message == 0x312:
            act(m.wParam)


def parse_options(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version="古法截屏 " + VERSION)
    p.add_argument("picture", nargs="?", metavar="图片", help="已有的截图；不给就等快捷键")
    p.add_argument("-o", metavar="照片", help="存到哪里，总是 JPEG；默认放在原图旁边，现拍的放在“图片/古法截屏”")
    styles = p.add_mutually_exclusive_group()
    styles.add_argument("-s", dest="style", type=way, metavar="手法", help="、".join(STYLES) + "、随机；默认稳拍")
    styles.add_argument("--preset", metavar="预设.json", help="读取自定义手法，可追加微调参数")
    p.add_argument("--save-preset", metavar="预设.json", help="保存手法和微调项，省略图片和截图范围时只保存预设")
    p.add_argument("--live", action="store_true", help="再拍一段实况，和照片同名的 .mov")
    p.add_argument("-d", dest="device", choices=["笔记本", "显示器"], help="默认随机")
    p.add_argument("--me", metavar="照片", help="深色屏幕里映出的人换成这张；抠掉背景的 PNG 会站进房间里")
    p.add_argument("--thumb", action="store_true", help="手指入镜")
    part = p.add_mutually_exclusive_group()
    part.add_argument("--full", action="store_true", help="马上拍整屏；带图片时表示它是整屏")
    part.add_argument("--area", action="store_true", help="马上拍一块；带图片时表示它只是一块")
    p.add_argument("--seed", type=lambda v: abs(int(v)), help="同一张截图、同一个数，拍出来一样")
    adjustments = p.add_argument_group("效果微调（命令行优先，水碗和手抄仅适用 JPEG 质量）")
    for name, (lower, upper, description) in EFFECTS.items():
        adjustments.add_argument("--" + name, type=float, metavar="%d..%d" % (lower, upper), help=description)
    options = p.parse_args(args)
    options.style = options.style or "稳拍"
    options.effects = {}
    if options.preset is not None:
        try:
            options.style, options.effects = load_preset(options.preset)
        except (OSError, ValueError) as error:
            p.error("读不了预设 %s：%s" % (options.preset, error))
    for name in EFFECTS:
        value = vars(options).pop(name)
        if value is not None:
            options.effects[name] = value
    try:
        options.effects = validate_effects(options.effects)
    except ValueError as error:
        p.error(str(error))
    listening = options.picture is None and options.save_preset is None and not (options.full or options.area)
    if listening and not (MAC or WINDOWS):
        p.error("Linux 上没有快捷键，请给一张图片")
    return options


def main():
    if WINDOWS:
        u = ctypes.windll.user32
        try:                                                                  # every display with its own scaling, from Windows 10 1703
            u.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            if not u.SetProcessDpiAwarenessContext(-4):
                u.SetProcessDPIAware()
        except AttributeError:
            u.SetProcessDPIAware()
        for f in (sys.stdout, sys.stderr):
            if hasattr(f, "reconfigure"):
                f.reconfigure(encoding="utf-8")
    o = parse_options()
    if o.save_preset is not None:
        try:
            preset_path = save_preset(o.save_preset, o.style, o.effects)
        except (OSError, ValueError) as error:
            sys.exit("保存不了预设：%s" % error)
        print("预设已保存：%s" % preset_path, flush=True)
        if o.picture is None and not (o.full or o.area):
            return
    for s in () if WINDOWS else (signal.SIGHUP, signal.SIGTERM):
        if signal.getsignal(s) != signal.SIG_IGN:                             # nohup
            signal.signal(s, lambda *_: (tidy(), os._exit(1)))
    if o.me is not None:
        try:
            o.me = portrait(o.me)
        except (OSError, Image.DecompressionBombError) as e:
            sys.exit("读不了倒影用的照片：%s" % e)
    if o.picture is not None:
        try:
            path = where(o.o, Path(o.picture).parent / (Path(o.picture).stem + "-古法.jpg"))
            with opened(o.picture) as im:
                whole = True if o.full else False if o.area else None
                photo, sc = shoot(im, choose(o), o.device, o.thumb, o.seed, whole, o.me, effects=o.effects)
            path = save(photo, path, o.live, sc.quality)
            if o.live:
                rinse(photo, sc, path)
        except (OSError, Image.DecompressionBombError) as e:
            sys.exit("读写不了：%s" % e)
        except KeyboardInterrupt:
            sys.exit(130)
        return print(path)
    busy, darkroom = threading.Lock(), Darkroom()

    def act(which):
        def work():
            if busy.acquire(blocking=False):
                try:
                    take(which == 2, o, None, darkroom)
                except Exception as e:
                    print("没拍成：%s" % e, flush=True)
                finally:
                    busy.release()
            else:
                print("上一张还没拍完", flush=True)
        threading.Thread(target=work, daemon=True).start()
    if o.full or o.area:
        try:
            sys.exit(0 if take(o.area, o) else 1)
        except (OSError, RuntimeError) as e:
            sys.exit(str(e))
        except KeyboardInterrupt:
            sys.exit(130)

    def found(path, area):
        with busy:
            try:
                with Image.open(path) as im:
                    im.load()
                take(area, o, im, darkroom)
            except Exception as e:
                print("没拍成：%s" % e, flush=True)
    key = "⌘⇧" if MAC else "Ctrl+Shift+"
    print("%s3 拍整屏   %s4 拍一块   Ctrl+C 收工" % (key, key), flush=True)
    keep = on_leave(busy, darkroom)                                                     # noqa: F841, Windows calls it later
    if MAC:
        try:
            watch(screenshots(), found)
        except RuntimeError as e:
            print(e, file=sys.stderr, flush=True)
            darkroom.pool.shutdown()
            sys.exit(1)
    listen(act)


if __name__ == "__main__":
    main()
