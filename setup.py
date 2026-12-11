import sys

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class BuildOptionalExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as e:
            print("Warning: extension build failed:", e)
            print("Falling back to pure Python mode.")

    def get_export_symbols(self, ext):
        return ext.export_symbols

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:
            print(f"Warning: building extension {ext.name} failed:", e)
            print("Skipping.")


fastmarlin = Extension(
    "marlinpy.core._fastmarlin",
    sources=["marlinpy/core/fastmarlin.c"],
    extra_compile_args=["/O2", "/fp:fast"] if sys.platform == "win32" else ["-Ofast"],
    export_symbols=["marlin_deconv"],
)

setup(
    name="marlinpy",
    ext_modules=[fastmarlin],
    cmdclass={"build_ext": BuildOptionalExt},
)
