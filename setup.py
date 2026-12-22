import sys
import os
import glob
import torch
import platform
from pathlib import Path
from setuptools import Extension, setup
from torch.utils import cpp_extension
import sysconfig
from importlib.metadata import version

def parse_library_names(libdir):
    library_names = []
    for root, _, files in os.walk(libdir):
        for file in files:
            if file.endswith((".a", ".so", ".dylib")):
                file_name = os.path.basename(file)
                library_names.append(file_name[3:].rsplit(".", 1)[0])

    # add system netcdf library
    library_names.extend(['netcdf'])

    # move current library name to first
    # 1) non-cuda libs first (consumers)
    harp_non_cuda = [l for l in library_names if l.startswith("harp") and "cuda" not in l]
    # 2) cuda libs last (providers)
    harp_cuda = [l for l in library_names if l.startswith("harp") and "cuda" in l]
    # 3) everything else
    other = [l for l in library_names if not l.startswith("harp")]
    return harp_non_cuda + other + harp_cuda

site_dir = sysconfig.get_paths()["purelib"]

current_dir = os.getenv("WORKSPACE", Path().absolute())
include_dirs = [
    f"{current_dir}",
    f"{current_dir}/build",
    f"{current_dir}/build/_deps/fmt-src/include",
    f'{current_dir}/build/_deps/yaml-cpp-src/include',
    f"{site_dir}/pydisort",
]

# add homebrew directories if on MacOS
lib_dirs = [f"{current_dir}/build/lib"]
if platform.system() == 'Darwin':
    lib_dirs.extend(['/opt/homebrew/lib'])
else:
    lib_dirs.extend(['/lib64/', '/usr/lib/x86_64-linux-gnu/'])

libraries = parse_library_names(f"{current_dir}/build/lib")

if sys.platform == "darwin":
    extra_link_args = [
        "-Wl,-rpath,@loader_path/lib",
        "-Wl,-rpath,@loader_path/../torch/lib",
        "-Wl,-rpath,@loader_path/../pydisort/lib",
    ]
else:
    # ubuntu system has an aggressive linker that removes unused shared libs
    # add cuda library explicitly if built with cuda
    cuda_linker = []
    cuda_libraries = [lib for lib in libraries if "cuda" in lib]
    if cuda_libraries:
        for lib in cuda_libraries:
            libraries.remove(lib)
        cuda_linker = (
            ["-Wl,--no-as-needed"]
            + [f"-l{lib}" for lib in cuda_libraries]
            + ["-Wl,--as-needed"]
            )

    extra_link_args = [
        "-Wl,-rpath,$ORIGIN/lib",
        "-Wl,-rpath,$ORIGIN/../torch/lib",
        "-Wl,-rpath,$ORIGIN/../pydisort/lib",
    ]
    extra_link_args += cuda_linker

# pyharp's library allocates pydisort objects, so it runs only with the pydisort CMake built it against
pydisort_version = Path(f"{current_dir}/build/pydisort_version.txt").read_text().strip()
if version("pydisort") != pydisort_version:
    sys.exit(f"pyharp: libharp was built against pydisort {pydisort_version}, but this build environment has "
             f"pydisort {version('pydisort')}; build with pydisort=={pydisort_version} (--no-build-isolation)")

ext_module = cpp_extension.CppExtension(
    name='pyharp.pyharp',
    sources=glob.glob('python/csrc/*.cpp'),
    include_dirs=include_dirs,
    library_dirs=lib_dirs,
    libraries=libraries,
    extra_compile_args=['-Wno-attributes'],
    define_macros=[("PYDISORT_BUILD_VERSION", f'"{pydisort_version}"')],
    extra_link_args=extra_link_args,
    )

# Plain pybind11 module: it does not link torch or libharp.
line_kernel_module = Extension(
    name='pyharp.spectra._line_kernel',
    sources=['python/spectra/csrc/line_kernel.cpp'],
    include_dirs=cpp_extension.include_paths(),
    language='c++',
    extra_compile_args=['-std=c++17', '-O3', '-fno-math-errno'],
    )

setup(
    package_dir={"pyharp": "python"},
    install_requires=["hitran-api", "matplotlib", "netCDF4", "numpy", "pandas", f"pydisort=={pydisort_version}", "scipy",
                      "xarray"],
    ext_modules=[ext_module, line_kernel_module],
    cmdclass={"build_ext": cpp_extension.BuildExtension},
)
