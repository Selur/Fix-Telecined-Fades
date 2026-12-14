#include "Shared.hpp"
#include "cpufeatures.hpp"

extern auto VS_CC fixfadesGetFrameInteger(int, int, void *, void **, VSFrameContext *, VSCore *, const VSAPI *)->const VSFrame *;

#if FTF_X86
extern auto VS_CC fixfadesGetFrame_AVX_FMA(int, int, void *, void **, VSFrameContext *, VSCore *, const VSAPI *)->const VSFrame *;
#endif

auto VS_CC fixfadesGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)->const VSFrame * {
	auto d = reinterpret_cast<FixFadesData *>(instanceData);
	if (activationReason == arInitial)
		vsapi->requestFrameFilter(n, d->node, frameCtx);
	else if (activationReason == arAllFramesReady) {
		auto src = vsapi->getFrameFilter(n, d->node, frameCtx);
		auto fi = &d->vi->format;
		auto height = vsapi->getFrameHeight(src, 0);
		auto width = vsapi->getFrameWidth(src, 0);
		auto dst = vsapi->newVideoFrame(fi, width, height, src, core);
		for (auto plane = 0; plane < fi->numPlanes; ++plane) {
			auto height = vsapi->getFrameHeight(src, plane);
			auto width = vsapi->getFrameWidth(src, plane);
			auto srcp = reinterpret_cast<const float **>(alloca(height * sizeof(void *)));
			auto dstp = reinterpret_cast<float **>(alloca(height * sizeof(void *)));
			auto TopFieldSum = 0., BottomFieldSum = 0., CurrentBaseColor = d->color[plane];
			auto Initialize = [&]() {
				auto src_stride = vsapi->getStride(src, plane) / sizeof(float);
				auto dst_stride = vsapi->getStride(dst, plane) / sizeof(float);
				for (auto i = 0; i < height; ++i) {
					srcp[i] = reinterpret_cast<const float *>(vsapi->getReadPtr(src, plane)) + i * src_stride;
					dstp[i] = reinterpret_cast<float *>(vsapi->getWritePtr(dst, plane)) + i * dst_stride;
				}
			};
			auto FixFadesPrepare = [&]() {
				for (auto y = 0; y < height; ++y)
					if (y % 2 == false)
						for (auto x = 0; x < width; ++x)
							TopFieldSum += srcp[y][x] - CurrentBaseColor;
					else
						for (auto x = 0; x < width; ++x)
							BottomFieldSum += srcp[y][x] - CurrentBaseColor;
			};
			auto FixFadesMode0 = [&]() {
				auto MeanSum = (TopFieldSum + BottomFieldSum) / 2.;
				for (auto y = 0; y < height; ++y)
					if (y % 2 == false)
						for (auto x = 0; x < width; ++x)
							dstp[y][x] = static_cast<float>((srcp[y][x] - CurrentBaseColor) * MeanSum / TopFieldSum + CurrentBaseColor);
					else
						for (auto x = 0; x < width; ++x)
							dstp[y][x] = static_cast<float>((srcp[y][x] - CurrentBaseColor) * MeanSum / BottomFieldSum + CurrentBaseColor);
			};
			// Scales one field to ReferenceSum and copies the other one; with an odd height the top field has one line more.
			auto MatchField = [&](auto ReferenceSum) {
				auto ScaleTop = ReferenceSum != TopFieldSum;
				auto FieldSum = ScaleTop ? TopFieldSum : BottomFieldSum;
				for (auto y = ScaleTop ? 0 : 1; y < height; y += 2)
					for (auto x = 0; x < width; ++x)
						dstp[y][x] = static_cast<float>((srcp[y][x] - CurrentBaseColor) * ReferenceSum / FieldSum + CurrentBaseColor);
				for (auto y = ScaleTop ? 1 : 0; y < height; y += 2)
					std::memcpy(dstp[y], srcp[y], width * sizeof(float));
			};
			auto FixFadesMode1 = [&]() {
				MatchField(std::min(TopFieldSum, BottomFieldSum));
			};
			auto FixFadesMode2 = [&]() {
				MatchField(std::max(TopFieldSum, BottomFieldSum));
			};
			auto GetNormalizedDifference = [&]() {
				auto FieldPixelCount = static_cast<int64_t>(width) * height / 2;
				return std::abs(TopFieldSum - BottomFieldSum) / FieldPixelCount;
			};
			Initialize();
			FixFadesPrepare();
			if (GetNormalizedDifference() < d->threshold)
				CopyPlane(dstp, srcp, width, height);
			else
				switch (d->mode) {
				case 0:
					FixFadesMode0();
					break;
				case 1:
					FixFadesMode1();
					break;
				case 2:
					FixFadesMode2();
					break;
				default:
					break;
				}
		}
		vsapi->freeFrame(src);
		return dst;
	}
	return nullptr;
}

auto VS_CC fixfadesFree(void *instanceData, VSCore *core, const VSAPI *vsapi)->void {
	auto d = reinterpret_cast<FixFadesData *>(instanceData);
	delete d;
}

auto VS_CC fixfadesCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi)->void {
	auto d = new FixFadesData{ in, out, vsapi };
	if (d->illformed) {
		delete d;
		return;
	}
	VSFilterDependency deps[] = { { d->node, rpStrictSpatial } };
	auto GetFrame = fixfadesGetFrame;
#if FTF_X86
	if (d->optimization && CPUHasAVXFMA())
		GetFrame = fixfadesGetFrame_AVX_FMA;
#endif
	if (d->vi->format.sampleType == stInteger)
		GetFrame = fixfadesGetFrameInteger;
	vsapi->createVideoFilter(out, "FixFades", d->vi, GetFrame, fixfadesFree, fmParallel, deps, 1, d, core);
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
	vspapi->configPlugin("com.deinterlace.ftf", "ftf", "Fix Telecined Fades", VS_MAKE_VERSION(6, 2), VAPOURSYNTH_API_VERSION, 0, plugin);
	vspapi->registerFunction("FixFades",
		"clip:vnode;"
		"mode:int:opt;"
		"threshold:float:opt;"
		"color:float[]:opt;"
		"opt:int:opt;",
		"clip:vnode;", fixfadesCreate, nullptr, plugin);
}
