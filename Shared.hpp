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

struct FixFadesData final {
	const VSAPI *vsapi = nullptr;
	VSNode *node = nullptr;
	const VSVideoInfo *vi = nullptr;
	bool illformed = false;
	int64_t mode = 0;
	double threshold = 0.;
	double color[3] = { 0., 0., 0. };
	bool optimization = false;
	FixFadesData(const VSMap *in, VSMap *out, const VSAPI *api) {
		vsapi = api;
		auto err = 0;
		auto InputColorChannelCount = vsapi->mapNumElements(in, "color");
		node = vsapi->mapGetNode(in, "clip", 0, nullptr);
		vi = vsapi->getVideoInfo(node);
		if (!vsh::isConstantVideoFormat(vi) || vi->format.sampleType != stFloat || vi->format.bitsPerSample < 32) {
			vsapi->mapSetError(out, "FixFades: input clip must be single precision fp, with constant dimensions.");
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
		optimization = !!vsapi->mapGetInt(in, "opt", 0, &err);
		if (err)
			optimization = true;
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
