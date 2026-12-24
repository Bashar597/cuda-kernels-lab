"""Builds the PyTorch extension: pip install --no-build-isolation ."""
from glob import glob
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="labops",
    version="0.1.0",
    description="CUDA matmul, softmax and LayerNorm kernels as PyTorch operators",
    packages=["labops"],
    package_dir={"": "python"},
    ext_modules=[
        CUDAExtension(
            name="labops._C",
            sources=["python/labops/ops.cpp", *sorted(glob("src/*/*.cpp")), *sorted(glob("src/*/*.cu"))],
            include_dirs=[str(Path(__file__).resolve().parent / "include")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
