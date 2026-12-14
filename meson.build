project('Fix Telecined Fades', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++14'],
  meson_version : '>=0.51.0',
  license : 'GPL-3.0',
  version : '6.2.0'
)

# Prefer system VapourSynth headers, fall back to the vendored API 4 headers.
system_vs_dep = dependency('vapoursynth', version : '>=55', required : false)
if system_vs_dep.found()
  vapoursynth_dep = system_vs_dep.partial_dependency(compile_args : true, includes : true)
else
  vapoursynth_dep = declare_dependency(include_directories : include_directories('include/vapoursynth'))
endif

cxx = meson.get_compiler('cpp')
link_with = []
# Separate multiply and add, so the C++ and SIMD kernels of the integer path give the same bytes.
add_project_arguments(cxx.get_supported_arguments('-ffp-contract=off'), language : 'cpp')

# The AVX/FMA path exists on x86 only; Source.cpp picks it at runtime when the CPU supports both.
if host_machine.cpu_family() in ['x86', 'x86_64']
  avx_args = cxx.get_argument_syntax() == 'msvc' ? ['/arch:AVX'] : ['-mavx', '-mfma']
  # clang-cl takes MSVC syntax but, unlike cl, needs FMA enabled explicitly
  if cxx.get_id() == 'clang-cl'
    avx_args += '-mfma'
  endif
  link_with += static_library('avxfma', 'Source_AVX_FMA.cpp',
    cpp_args : avx_args,
    dependencies : vapoursynth_dep,
    pic : true,
    gnu_symbol_visibility : 'hidden',
    install : false
  )
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
suffix = host_machine.system() == 'darwin' ? 'dylib' : []

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  libdir = join_paths(get_option('prefix'), get_option('libdir'))
  if system_vs_dep.found()
    libdir = system_vs_dep.get_variable(pkgconfig : 'libdir', default_value : libdir)
  endif
  install_dir = join_paths(libdir, 'vapoursynth')
endif

shared_module('fixtelecinedfades', ['Source.cpp', 'Integer.cpp'],
  link_with : link_with,
  dependencies : vapoursynth_dep,
  install : true,
  install_dir : install_dir,
  name_suffix : suffix,
  gnu_symbol_visibility : 'hidden'
)
