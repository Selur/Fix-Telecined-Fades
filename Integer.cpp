// Integer input (8-16 bit): the float algorithm in integer units, no conversion to float and back.
#include "Shared.hpp"

#if FTF_X86
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define FTF_NEON 1
#include <arm_neon.h>
#endif

namespace {

template <typename T>
uint64_t SumC(const T *row, int width) {
	uint64_t s = 0;
	for (auto x = 0; x < width; ++x)
		s += row[x];
	return s;
}

template <typename T>
inline T ScalePixel(T x, float k, float o, float peak) {
	auto v = static_cast<float>(x) * k;
	v = v + o;
	v = v > 0.f ? v : 0.f;
	v = v < peak ? v : peak;
	return static_cast<T>(static_cast<int>(std::nearbyint(v)));
}

template <typename T>
void ScaleC(const T *src, T *dst, int width, float k, float o, float peak) {
	for (auto x = 0; x < width; ++x)
		dst[x] = ScalePixel(src[x], k, o, peak);
}

#if FTF_X86
uint64_t Sum8Sse2(const uint8_t *row, int width) {
	auto acc = _mm_setzero_si128();
	auto x = 0;
	for (; x + 16 <= width; x += 16)
		acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row + x)), _mm_setzero_si128()));
	alignas(16) uint64_t a[2];
	_mm_store_si128(reinterpret_cast<__m128i *>(a), acc);
	return a[0] + a[1] + SumC(row + x, width - x);
}

uint64_t Sum16Sse2(const uint16_t *row, int width) {
	// 32 bit lanes hold up to 65535 * width / 4, enough for any frame width VapourSynth allows in practice.
	auto acc = _mm_setzero_si128();
	const auto zero = _mm_setzero_si128();
	auto x = 0;
	for (; x + 8 <= width; x += 8) {
		const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + x));
		acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_unpacklo_epi16(v, zero), _mm_unpackhi_epi16(v, zero)));
	}
	alignas(16) uint32_t a[4];
	_mm_store_si128(reinterpret_cast<__m128i *>(a), acc);
	return uint64_t{ a[0] } + a[1] + a[2] + a[3] + SumC(row + x, width - x);
}

inline __m128i ScaleLanes(__m128i v, __m128 k, __m128 o, __m128 peak) {
	auto f = _mm_mul_ps(_mm_cvtepi32_ps(v), k);
	f = _mm_add_ps(f, o);
	f = _mm_min_ps(_mm_max_ps(f, _mm_setzero_ps()), peak);
	return _mm_cvtps_epi32(f);
}

void Scale8Sse2(const uint8_t *src, uint8_t *dst, int width, float k, float o, float peak) {
	const auto vk = _mm_set1_ps(k), vo = _mm_set1_ps(o), vp = _mm_set1_ps(peak);
	const auto zero = _mm_setzero_si128();
	auto x = 0;
	for (; x + 16 <= width; x += 16) {
		const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x));
		const auto lo = _mm_unpacklo_epi8(v, zero), hi = _mm_unpackhi_epi8(v, zero);
		const auto a = _mm_packs_epi32(ScaleLanes(_mm_unpacklo_epi16(lo, zero), vk, vo, vp), ScaleLanes(_mm_unpackhi_epi16(lo, zero), vk, vo, vp));
		const auto b = _mm_packs_epi32(ScaleLanes(_mm_unpacklo_epi16(hi, zero), vk, vo, vp), ScaleLanes(_mm_unpackhi_epi16(hi, zero), vk, vo, vp));
		_mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), _mm_packus_epi16(a, b));
	}
	ScaleC(src + x, dst + x, width - x, k, o, peak);
}

void Scale16Sse2(const uint16_t *src, uint16_t *dst, int width, float k, float o, float peak) {
	const auto vk = _mm_set1_ps(k), vo = _mm_set1_ps(o), vp = _mm_set1_ps(peak);
	const auto zero = _mm_setzero_si128();
	const auto bias32 = _mm_set1_epi32(32768);
	const auto bias16 = _mm_set1_epi16(-32768);
	auto x = 0;
	for (; x + 8 <= width; x += 8) {
		const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x));
		// signed pack of value - 32768, then back: SSE2 has no unsigned 32 -> 16 bit pack
		const auto a = _mm_sub_epi32(ScaleLanes(_mm_unpacklo_epi16(v, zero), vk, vo, vp), bias32);
		const auto b = _mm_sub_epi32(ScaleLanes(_mm_unpackhi_epi16(v, zero), vk, vo, vp), bias32);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), _mm_xor_si128(_mm_packs_epi32(a, b), bias16));
	}
	ScaleC(src + x, dst + x, width - x, k, o, peak);
}
#elif FTF_NEON
uint64_t Sum8Neon(const uint8_t *row, int width) {
	auto acc = vdupq_n_u32(0);
	auto x = 0;
	for (; x + 16 <= width; x += 16)
		acc = vpadalq_u16(acc, vpaddlq_u8(vld1q_u8(row + x)));
	return vaddlvq_u32(acc) + SumC(row + x, width - x);
}

uint64_t Sum16Neon(const uint16_t *row, int width) {
	auto acc = vdupq_n_u32(0);
	auto x = 0;
	for (; x + 8 <= width; x += 8)
		acc = vpadalq_u16(acc, vld1q_u16(row + x));
	return vaddlvq_u32(acc) + SumC(row + x, width - x);
}

inline uint32x4_t ScaleLanes(uint32x4_t v, float32x4_t k, float32x4_t o, float32x4_t peak) {
	auto f = vmulq_f32(vcvtq_f32_u32(v), k);
	f = vaddq_f32(f, o);
	f = vminq_f32(vmaxq_f32(f, vdupq_n_f32(0.f)), peak);
	return vcvtnq_u32_f32(f);
}

void Scale8Neon(const uint8_t *src, uint8_t *dst, int width, float k, float o, float peak) {
	const auto vk = vdupq_n_f32(k), vo = vdupq_n_f32(o), vp = vdupq_n_f32(peak);
	auto x = 0;
	for (; x + 16 <= width; x += 16) {
		const auto v = vld1q_u8(src + x);
		const auto lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
		const auto a = vcombine_u16(vmovn_u32(ScaleLanes(vmovl_u16(vget_low_u16(lo)), vk, vo, vp)), vmovn_u32(ScaleLanes(vmovl_u16(vget_high_u16(lo)), vk, vo, vp)));
		const auto b = vcombine_u16(vmovn_u32(ScaleLanes(vmovl_u16(vget_low_u16(hi)), vk, vo, vp)), vmovn_u32(ScaleLanes(vmovl_u16(vget_high_u16(hi)), vk, vo, vp)));
		vst1q_u8(dst + x, vcombine_u8(vmovn_u16(a), vmovn_u16(b)));
	}
	ScaleC(src + x, dst + x, width - x, k, o, peak);
}

void Scale16Neon(const uint16_t *src, uint16_t *dst, int width, float k, float o, float peak) {
	const auto vk = vdupq_n_f32(k), vo = vdupq_n_f32(o), vp = vdupq_n_f32(peak);
	auto x = 0;
	for (; x + 8 <= width; x += 8) {
		const auto v = vld1q_u16(src + x);
		const auto a = vmovn_u32(ScaleLanes(vmovl_u16(vget_low_u16(v)), vk, vo, vp));
		const auto b = vmovn_u32(ScaleLanes(vmovl_u16(vget_high_u16(v)), vk, vo, vp));
		vst1q_u16(dst + x, vcombine_u16(a, b));
	}
	ScaleC(src + x, dst + x, width - x, k, o, peak);
}
#endif

// Offset and scale that map the float value v of a plane to v * scale + offset in integer units, as zimg does.
void IntegerUnits(const VSVideoFormat &f, int plane, bool fullRange, double &offset, double &scale) {
	const auto s = f.bitsPerSample - 8;
	const double peak = static_cast<double>((1 << f.bitsPerSample) - 1);
	const bool chroma = f.colorFamily == cfYUV && plane > 0;
	if (f.colorFamily == cfRGB || fullRange) {
		offset = chroma ? static_cast<double>(1 << (f.bitsPerSample - 1)) : 0.;
		scale = peak;
	} else {
		offset = static_cast<double>((chroma ? 128 : 16) << s);
		scale = static_cast<double>((chroma ? 224 : 219) << s);
	}
}

inline uint64_t RowSum(const IntegerKernels &k, const uint8_t *row, int width) { return k.sum8(row, width); }
inline uint64_t RowSum(const IntegerKernels &k, const uint16_t *row, int width) { return k.sum16(row, width); }
inline void RowScale(const IntegerKernels &k, const uint8_t *src, uint8_t *dst, int width, float a, float o, float peak) {
	k.scale8(src, dst, width, a, o, peak);
}
inline void RowScale(const IntegerKernels &k, const uint16_t *src, uint16_t *dst, int width, float a, float o, float peak) {
	k.scale16(src, dst, width, a, o, peak);
}

template <typename T>
void ProcessPlane(const FixFadesData *d, int plane, bool fullRange, const uint8_t *srcBase, ptrdiff_t srcStride,
	uint8_t *dstBase, ptrdiff_t dstStride, int width, int height) {
	const auto &f = d->vi->format;
	auto src = [&](int y) { return reinterpret_cast<const T *>(srcBase + y * srcStride); };
	auto dst = [&](int y) { return reinterpret_cast<T *>(dstBase + y * dstStride); };
	auto copy = [&](int y) { std::memcpy(dst(y), src(y), width * sizeof(T)); };

	uint64_t top = 0, bottom = 0;
	for (auto y = 0; y < height; ++y)
		(y % 2 == 0 ? top : bottom) += RowSum(d->kernels, src(y), width);

	double offset, scale;
	IntegerUnits(f, plane, fullRange, offset, scale);
	const auto base = offset + d->color[plane] * scale;
	const auto topPixels = static_cast<double>((height + 1) / 2) * width;
	const auto bottomPixels = static_cast<double>(height / 2) * width;
	const auto TopFieldSum = static_cast<double>(top) - base * topPixels;
	const auto BottomFieldSum = static_cast<double>(bottom) - base * bottomPixels;

	// Same threshold as the float path: the average field difference per pixel in float units.
	const auto FieldPixelCount = static_cast<int64_t>(width) * height / 2;
	if (FieldPixelCount == 0 || std::abs(TopFieldSum - BottomFieldSum) / FieldPixelCount / scale < d->threshold) {
		for (auto y = 0; y < height; ++y)
			copy(y);
		return;
	}

	const auto peak = static_cast<float>((1 << f.bitsPerSample) - 1);
	// (x - base) * ReferenceSum / FieldSum + base, written as x * k + o
	auto scaleRow = [&](int y, double FieldSum, double ReferenceSum) {
		if (FieldSum == 0.) {
			copy(y);
			return;
		}
		const auto ratio = ReferenceSum / FieldSum;
		RowScale(d->kernels, src(y), dst(y), width, static_cast<float>(ratio), static_cast<float>(base - base * ratio), peak);
	};

	if (d->mode == 0) {
		const auto MeanSum = (TopFieldSum + BottomFieldSum) / 2.;
		for (auto y = 0; y < height; ++y)
			scaleRow(y, y % 2 == 0 ? TopFieldSum : BottomFieldSum, MeanSum);
		return;
	}
	const auto ReferenceSum = d->mode == 1 ? std::min(TopFieldSum, BottomFieldSum) : std::max(TopFieldSum, BottomFieldSum);
	const auto ScaleTop = ReferenceSum != TopFieldSum;
	const auto FieldSum = ScaleTop ? TopFieldSum : BottomFieldSum;
	for (auto y = ScaleTop ? 0 : 1; y < height; y += 2)
		scaleRow(y, FieldSum, ReferenceSum);
	for (auto y = ScaleTop ? 1 : 0; y < height; y += 2)
		copy(y);
}

}

bool SelectIntegerKernels(int64_t opt, IntegerKernels *kernels) {
	const IntegerKernels c = { SumC<uint8_t>, SumC<uint16_t>, ScaleC<uint8_t>, ScaleC<uint16_t> };
	if (opt == 0) {
		*kernels = c;
		return true;
	}
#if FTF_X86
	if (opt == 1 || opt == 2) {
		*kernels = { Sum8Sse2, Sum16Sse2, Scale8Sse2, Scale16Sse2 };
		return true;
	}
#elif FTF_NEON
	if (opt == 1 || opt == 3) {
		*kernels = { Sum8Neon, Sum16Neon, Scale8Neon, Scale16Neon };
		return true;
	}
#else
	if (opt == 1) {
		*kernels = c;
		return true;
	}
#endif
	return false;
}

auto VS_CC fixfadesGetFrameInteger(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi)->const VSFrame * {
	auto d = reinterpret_cast<FixFadesData *>(instanceData);
	if (activationReason == arInitial) {
		vsapi->requestFrameFilter(n, d->node, frameCtx);
		return nullptr;
	}
	if (activationReason != arAllFramesReady)
		return nullptr;
	auto src = vsapi->getFrameFilter(n, d->node, frameCtx);
	const auto fi = &d->vi->format;
	auto dst = vsapi->newVideoFrame(fi, vsapi->getFrameWidth(src, 0), vsapi->getFrameHeight(src, 0), src, core);
	// _Range: 1 full, 0 limited; older cores set _ColorRange: 0 full, 1 limited. Without either limited, as zimg assumes.
	const auto props = vsapi->getFramePropertiesRO(src);
	auto err = 0;
	auto fullRange = vsapi->mapGetInt(props, "_Range", 0, &err) == 1;
	if (err) {
		const auto colorRange = vsapi->mapGetInt(props, "_ColorRange", 0, &err);
		fullRange = !err && colorRange == 0;
	}
	for (auto plane = 0; plane < fi->numPlanes; ++plane) {
		const auto width = vsapi->getFrameWidth(src, plane);
		const auto height = vsapi->getFrameHeight(src, plane);
		const auto sp = vsapi->getReadPtr(src, plane);
		const auto ss = vsapi->getStride(src, plane);
		auto dp = vsapi->getWritePtr(dst, plane);
		const auto ds = vsapi->getStride(dst, plane);
		if (fi->bytesPerSample == 1)
			ProcessPlane<uint8_t>(d, plane, fullRange, sp, ss, dp, ds, width, height);
		else
			ProcessPlane<uint16_t>(d, plane, fullRange, sp, ss, dp, ds, width, height);
	}
	vsapi->freeFrame(src);
	return dst;
}
