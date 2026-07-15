import setuptools

setuptools.setup(
    name="LqrController",
    version="0.0.1",
    author="Sebastian Jennen",
    author_email="sj@imagearts.de",
    description="LqrController",
    packages=setuptools.find_packages(),
    python_requires='>=3.6',
    install_requires=['requests'],
    scripts=['LqrController.py']
)