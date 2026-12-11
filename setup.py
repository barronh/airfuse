import setuptools

short_description = (
    "airfuse provides several data fusion techniques designed to work with"
    + " AirNow, PurpleAir, NOAA's Air Quality Forecast and NASA's Composition "
    + " Forecast."
)
with open("README.md", "r") as fh:
    long_description = fh.read()

with open("airfuse/__init__.py", "r") as fh:
    for ll in fh:
        if ll.startswith('__version__'):
            exec(ll)
            break
    else:
        __version__ = 'x.y.z'

setuptools.setup(
    name="airfuse",
    version=__version__,
    author="Barron H. Henderson",
    author_email="barronh@gmail.com",
    description=short_description,
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/barronh/airfuse",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Development Status :: 4 - Beta",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.9',
    install_requires=[
        # ecmwf packages are specific only to the extent that installing
        # them seems to fail their own tests.
        "cfgrib", "eccodes>=1.2", "ecmwflibs",
        "numpy>=1.19.5",
        "scipy>=1.5.4",
        # Specific netCDF version had opendap issues, which likely
        # don't affect AirFuse anymore, but exclusions remain
        "netCDF4>=1.5.8,!=1.7.0,!=1.7.1",
        # Version requirements for pandas are feature requirements
        "pandas>=1.1.5",
        "pyproj>=2.6.1",
        "pyrsig",
        "scikit-learn",
        # Version requirements for xarray are feature requirements
        "xarray>=2023.11.0",
    ],
    extras_require={
        "geo": [
            # Exporting geojsons requires geopandas and shapely
            "geopandas", "shapely"
        ],
        "geo-nogap": [
            # Simplified geojsons can have visible gaps, which are addressed
            # in geopandas by the simplify_coverage method added in version
            # 1.1.0 that requires shapely 2.1 or greater. Because these
            # versions are not easily available for older Python versions,
            # airfuse preserves the potential gappy option.
            "geopandas>=1.1.0", "shapely>=2.1"
         ]
    }
)
