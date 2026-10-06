from setuptools import setup, Extension
import pybind11
import sys

if sys.platform == "win32":
    compile_args = ['/O2', '/openmp']
else:
    compile_args = ['-O3', '-fopenmp']

ext_modules = [
    Extension(
        "engines.tupa_core"
        ["tupa_core.cpp"],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=['-O3'],
        extra_link_args=compile_args,
    ),
]

setup(
    name="tupa_core",
    ext_modules=ext_modules,
)