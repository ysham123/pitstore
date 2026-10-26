"""Build script for the pitstore Python extension (pip install -e . or pip install .)."""

from glob import glob

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext = Pybind11Extension(
    "pitstore",
    sorted(glob("src/*.cpp")) + ["python/pitstore_module.cpp"],
    include_dirs=["include", "src"],
    cxx_std=20,
    extra_compile_args=["-O3", "-Wall", "-Wextra", "-Wpedantic"],
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
