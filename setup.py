# Copyright (c) CUHK AIH Lab.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from setuptools import find_packages, setup

with open("rnafm/version.py") as infile:
    exec(infile.read())

with open("README.md", encoding="utf-8") as f:
    readme = f.read()

setup(
    name="rnafm",
    version=version,
    description=(
        "RNA-FM ecosystem: foundation models for non-coding RNA (RNA-FM), coding "
        "sequences (CDS-FM) and full-length mRNA (mRNA-FMs), with interpretable "
        "Compact-Transformer-Layer task heads. From CUHK AIH Lab."
    ),
    long_description=readme,
    long_description_content_type="text/markdown",
    author="CUHK AIH Lab",
    url="https://github.com/ml4bio/RNA-FM",
    license="MIT",
    packages=find_packages(include=["rnafm", "rnafm.*"]),
    python_requires=">=3.8",
    install_requires=[
        "torch",
        "numpy",
        "pandas",
        "matplotlib",
        "huggingface_hub",
    ],
    extras_require={
        # only needed to draw sequence logos (rnafm.models.workflow.motif)
        "motif": ["logomaker"],
    },
    zip_safe=False,
)
