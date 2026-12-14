#pragma once
#include "VapourSynth4.h"
#include "VSHelper4.h"
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>

#if defined(_MSC_VER)
#include <malloc.h>
#else
#include <alloca.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define FTF_X86 1
#else
#define FTF_X86 0
#endif

// Row kernels of the integer path: exact row sums and the per-pixel scaling round(x * k + o), clamped to 0..peak.
struct IntegerKernels {
	uint64_t (*sum8)(const uint8_t *row, int width);
	uint64_t (*sum16)(const uint16_t *row, int width);
	void (*scale8)(const uint8_t *src, uint8_t *dst, int width, float k, float o, float peak);
	void (*scale16)(const uint16_t *src, uint16_t *dst, int width, float k, float o, float peak);
};

// opt: 0 C++, 1 fastest, 2 SSE2, 3 NEON; false when this CPU or build lacks the tier.
bool SelectIntegerKernels(int64_t opt, IntegerKernels *kernels);

struct FixFadesData final {
	const VSAPI *vsapi = nullptr;
	VSNode *node = nullptr;
	const VSVideoInfo *vi = nullptr;
	bool illformed = false;
	int64_t mode = 0;
	double threshold = 0.;
	double color[3] = { 0., 0., 0. };
	bool optimization = false;
	int64_t opt = 1;
	IntegerKernels kernels = {};
	FixFadesData(const VSMap *in, VSMap *out, const VSAPI *api) {
		vsapi = api;
		auto err = 0;
		auto InputColorChannelCount = vsapi->mapNumElements(in, "color");
		node = vsapi->mapGetNode(in, "clip", 0, nullptr);
		vi = vsapi->getVideoInfo(node);
		const auto &f = vi->format;
		const bool flt = f.sampleType == stFloat && f.bitsPerSample == 32;
		const bool integer = f.sampleType == stInteger && f.bitsPerSample >= 8 && f.bitsPerSample <= 16;
		if (!vsh::isConstantVideoFormat(vi) || !(flt || integer)) {
			vsapi->mapSetError(out, "FixFades: input clip must be 8-16 bit integer or single precision fp, with constant dimensions.");
			illformed = true;
			return;
		}
		mode = vsapi->mapGetInt(in, "mode", 0, &err);
		if (err)
			mode = 0;
		if (mode < 0 || mode > 2) {
			vsapi->mapSetError(out, "FixFades: mode must be 0, 1, or 2!");
			illformed = true;
			return;
		}
		threshold = vsapi->mapGetFloat(in, "threshold", 0, &err);
		if (err)
			threshold = 0.002;
		if (threshold < 0.) {
			vsapi->mapSetError(out, "FixFades: threshold must not be negative!");
			illformed = true;
			return;
		}
		if (InputColorChannelCount != -1) {
			if (vi->format.numPlanes != InputColorChannelCount) {
				vsapi->mapSetError(out, "FixFades: Invalid color value for the input colorspace!");
				illformed = true;
				return;
			}
			for (auto i = 0; i < vi->format.numPlanes; ++i)
				color[i] = vsapi->mapGetFloat(in, "color", i, nullptr);
		}
		opt = vsapi->mapGetInt(in, "opt", 0, &err);
		if (err)
			opt = 1;
		optimization = opt != 0;
		if (integer && !SelectIntegerKernels(opt, &kernels)) {
			vsapi->mapSetError(out, "FixFades: opt is not supported by this CPU or build!");
			illformed = true;
			return;
		}
	}
	FixFadesData(FixFadesData &&) = delete;
	FixFadesData(const FixFadesData &) = delete;
	auto &operator=(FixFadesData &&) = delete;
	auto &operator=(const FixFadesData &) = delete;
	~FixFadesData() {
		vsapi->freeNode(node);
	}
};

// Copies a whole plane line by line, the strides may be wider than the visible width.
inline void CopyPlane(float **dstp, const float **srcp, int width, int height) {
	for (auto y = 0; y < height; ++y)
		std::memcpy(dstp[y], srcp[y], width * sizeof(float));
}
