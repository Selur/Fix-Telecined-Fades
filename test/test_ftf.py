#!/usr/bin/env python3
"""Functional tests for the Fix Telecined Fades VapourSynth plugin.

Usage: python3 test/test_ftf.py [path/to/libfixtelecinedfades.so]

Without an argument the plugin is expected to be autoloaded (e.g. from the
installed wheel) or to be found in site-packages/vapoursynth/plugins.

Requires the vapoursynth Python module (R55 or newer).
"""
import glob
import os
import sys

import vapoursynth as vs

core = vs.core


def load_plugin(args):
    if args:
        core.std.LoadPlugin(args[0])
        return
    if hasattr(core, "ftf"):
        return
    # Wheel layout: site-packages/vapoursynth/plugins/<plugin>
    plugin_dir = os.path.join(os.path.dirname(vs.__file__), "plugins")
    for ext in ("*.so", "*.dll", "*.dylib"):
        for path in glob.glob(os.path.join(plugin_dir, "*fixtelecinedfades" + ext)):
            core.std.LoadPlugin(path)
            return
    raise SystemExit("FAIL: ftf plugin is neither autoloaded nor found in " + plugin_dir)


def check(cond, msg):
    if not cond:
        raise SystemExit("FAIL: " + msg)
    print("ok  ", msg)


def expect_error(fn, msg):
    try:
        fn()
    except vs.Error as e:
        check(True, "%s (%s)" % (msg, str(e).strip().splitlines()[-1]))
    else:
        raise SystemExit("FAIL: no error raised: " + msg)


def fields(top, bottom, width=64, height=32, fmt=vs.GRAYS):
    """A frame whose top field (even lines) is `top` and bottom field (odd lines) is `bottom`."""
    t = core.std.BlankClip(width=width, height=height // 2, format=fmt, length=1, color=[top] * (1 if fmt == vs.GRAYS else 3))
    b = core.std.BlankClip(width=width, height=height // 2, format=fmt, length=1, color=[bottom] * (1 if fmt == vs.GRAYS else 3))
    return core.std.Interleave([t, b]).std.DoubleWeave(tff=True)[0].std.SetFieldBased(0)


def rows(clip, plane=0):
    f = clip.get_frame(0)
    a = f[plane]
    return [a[y, 0] for y in range(f.height)], [a[y, x] for y in range(f.height) for x in range(f.width)]


def close(a, b, eps=1e-5):
    return all(abs(x - y) <= eps for x, y in zip(a, b))


def main():
    load_plugin(sys.argv[1:])
    check(hasattr(core, "ftf"), "plugin loaded (namespace ftf)")

    src = fields(0.4, 0.2)
    for opt in (False, True):
        col, _ = rows(core.ftf.FixFades(src, mode=0, opt=opt))
        check(close(col, [0.3] * 32), "mode 0 (opt=%s): both fields at the mean brightness" % opt)
        col, _ = rows(core.ftf.FixFades(src, mode=1, opt=opt))
        check(close(col, [0.2] * 32), "mode 1 (opt=%s): brighter field darkened" % opt)
        col, _ = rows(core.ftf.FixFades(src, mode=2, opt=opt))
        check(close(col, [0.4] * 32), "mode 2 (opt=%s): darker field brightened" % opt)

    # Width 21 is not a multiple of 8 (scalar tail) and leaves stride padding (line by line copy).
    odd = fields(0.4, 0.2, width=21, height=10)
    _, a = rows(core.ftf.FixFades(odd, mode=0, opt=False))
    _, b = rows(core.ftf.FixFades(odd, mode=0, opt=True))
    check(close(a, b) and close(a, [0.3] * len(a)), "width 21: C++ and AVX path agree")

    # Odd height: the top field has one line more, modes 1 and 2 must not touch a line below the frame.
    # The fields are matched by their sums (6 lines * 0.4 against 5 lines * 0.2), not by their means.
    tall = core.std.Crop(fields(0.4, 0.2, width=24, height=12), bottom=1)
    ratio = (6 * 0.4) / (5 * 0.2)
    for mode, top, bottom in ((1, 0.4 / ratio, 0.2), (2, 0.4, 0.2 * ratio)):
        for opt in (False, True):
            col, _ = rows(core.ftf.FixFades(tall, mode=mode, opt=opt))
            expected = [top if y % 2 == 0 else bottom for y in range(11)]
            check(len(col) == 11 and close(col, expected), "odd height, mode %d (opt=%s): every line written" % (mode, opt))

    same = fields(0.30, 0.3005, width=21, height=10)
    for opt in (False, True):
        _, out = rows(core.ftf.FixFades(same, threshold=0.002, opt=opt))
        _, ref = rows(same)
        check(out == ref, "difference below threshold (opt=%s): frame copied unchanged" % opt)

    rgb = fields(0.4, 0.2, fmt=vs.RGBS)
    out = core.ftf.FixFades(rgb, color=[0.1, 0.1, 0.1])
    col, _ = rows(out, plane=2)
    check(close(col, [0.3] * 32), "RGBS with base colour 0.1: every plane corrected")

    expect_error(lambda: core.ftf.FixFades(core.std.BlankClip(format=vs.YUV420P8)), "integer input rejected")
    expect_error(lambda: core.ftf.FixFades(src, mode=3), "mode 3 rejected")
    expect_error(lambda: core.ftf.FixFades(src, threshold=-1.0), "negative threshold rejected")
    expect_error(lambda: core.ftf.FixFades(src, color=[0.0, 0.0]), "colour count != plane count rejected")

    print("all tests passed")


if __name__ == "__main__":
    main()
