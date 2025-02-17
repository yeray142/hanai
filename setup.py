import setuptools

# Load the long_description from README.md
with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="hanai",
    version="0.0.1",
    author="yeray142",
    author_email="yeray.cordero@autonoma.cat",
    description="Quantum Computer Vision Library",
    long_description=long_description,
    long_description_content_type="text/markdown",
    urlpackages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Quantum Computing",
    ],
    python_requires='>=3.10',
    install_requires=[
        'torch',
        'numpy',
        'pennylane',
    ],
)