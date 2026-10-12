#pragma once
#include "Shared.hpp"

#if FTF_X86 && defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#endif

// True when the CPU and the operating system support AVX and FMA3.
inline bool CPUHasAVXFMA() {
#if !FTF_X86
	return false;
#elif defined(_MSC_VER)
	int Registers[4] = { 0, 0, 0, 0 };
	__cpuid(Registers, 1);
	const auto ecx = Registers[2];
	const bool fma3 = !!(ecx & (1 << 12));
	// OSXSAVE and AVX, then the OS has to save the YMM state.
	if (!((ecx & (1 << 27)) && (ecx & (1 << 28))))
		return false;
	const bool avx = ((_xgetbv(0) & 0x6) == 0x6);
	return avx && fma3;
#else
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
#endif
}
