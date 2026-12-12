from setuptools import setup, find_packages

setup(
    name='pyRMT',
    version='0.1',
    description='Reference Map Technique utilities',
    author='Saman Seifi',
    license='BSD-3-Clause',
    packages=find_packages(),  # Automatically finds pyRMT/
    install_requires=[
        'numpy',
        'scipy',
        'matplotlib',
        'h5py',
        'pyamg',
        'numba'
    ],
    extras_require={
        'fmm': ['scikit-fmm'],          # fast-marching level-set reinitialization
        'test': ['pytest', 'scikit-fmm'],
    },
    include_package_data=True,
    zip_safe=False,
)
