"""Setup script for BiSemAx — Bipolar Semantic Axes."""

from setuptools import find_packages, setup

setup(
    name="bisemax",
    version="0.1.0",
    author="Eustace Ebhotemhen",
    description="Bipolar Semantic Axes (BiSemAx) — extract signed layers of meaning from a corpus",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scikit-learn",
        "sentence-transformers",
        "torch",
        "pandas",
        "matplotlib",
        "jupyter",
        "notebook",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
)
