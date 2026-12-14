# Fix Telecined Fades
©2017 IFeelBloated, Fix Telecined Fades for VapourSynth

## License
GPL v3.0

## Description
The filter gives a mathematically perfect solution to such (fades were done AFTER telecine which made a picture perfect IVTC pretty much impossible) problem.
Unlike vinverse which works as a dumb blurring + contra-sharpening combo and very harmful to artifacts-free frames, this filter works by matching the brightness of top and bottom fields with statistical methods, and also harmless to healthy frames.

## Usage
```python
clip = core.ftf.FixFades(clip, mode=0, threshold=0.002, color=[0.0, 0.0, 0.0], opt=True)
```

## Options
* clip: Clip to be processed: 8-16 bit integer or 32 bit float.
  Integer clips are processed directly, without a conversion to float and back. `threshold` and `color` keep their float scale; they are mapped to integer units like zimg converts between integer and float: limited range (luma black at 16, neutral chroma at 128, scaled to the bit depth) unless `_Range` (or the older `_ColorRange`) says full range; RGB is always full range. The result matches the float round trip within one step; a field whose sum relative to the base colour is 0 is copied instead of producing NaN.

* mode: could be `0` (default), `1`, or `2`.
  * 0: Adjust the brightness of both fields to match the average brightness of 2 fields.
  * 1: Darken the brighter field to match the brightness of the darker field.
  * 2: Brighten the darker field to match the brightness of the brighter field.

* threshold: Threshold for the average difference per pixel, on a scale of `0.0` - `1.0`, but could go beyond `1.0`, the frame will remain untouched if the average difference between 2 fields goes below this value.

* color: Base color of the fade, default is `[0.0, 0.0, 0.0]`(black), in float units also for integer clips.

* opt: Call the fastest possible functions if `opt=True`, else call the C++ functions. The AVX/FMA functions exist on x86 only and are used when the CPU supports both.
  For integer clips the kernels are C++, SSE2 (x86) and NEON (arm64), all with the same output; `opt=2` (SSE2) and `opt=3` (NEON) force one, and a tier the CPU or build lacks is an error.

## VapourSynth API 4
This fork targets the VapourSynth API 4 (R55 and newer, required since R80). The namespace, the function and its arguments are unchanged.

Wheels for Windows x64, Linux x86_64 and macOS arm64 are attached to the GitHub releases:
```
pip install vapoursynth_ftf-<version>-py3-none-<platform>.whl
```
The wheel puts the plugin into `site-packages/vapoursynth/plugins`, where VapourSynth autoloads it.

## Building from sources
You need [The Meson Build System](http://mesonbuild.com/) installed; an assembler is no longer needed. Without system VapourSynth headers the vendored API 4 headers in `include/vapoursynth` are used.
```
$ meson setup build --buildtype release && ninja -C build
$ python3 test/test_ftf.py build/libfixtelecinedfades.so
```
