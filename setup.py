from setuptools import setup, Extension
import pybind11
import sys

if sys.platform == "win32":
    c_args = ['/O2', '/openmp']
    l_args = [] # O linker do MSVC não precisa da flag do OpenMP
else:
    c_args = ['-O3', '-fopenmp']
    l_args = ['-fopenmp']

ext_modules = [
    Extension(
        "engines.tupa_core",
        ["tupa_core.cpp"],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=c_args,
        extra_link_args=l_args,
    ),
]

setup(name="tupa_core", ext_modules=ext_modules)