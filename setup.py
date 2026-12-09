import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="HumSpectra",
    version="0.9.4",
    author="Kirill",
    author_email="mnbv21228@mail.ru",
    description="Обработка спектров уф и флуоресценции",
    long_description=long_description, 
    long_description_content_type="text/markdown",
    url="https://github.com/Eickland/Descriptor-calculation-functions-for-fluorescence-and-absorption-spectra-analyses.git",
    packages=setuptools.find_packages(),
    package_data={
        "HumSpectra.mass_spectra.pipeline.web": ["templates/*.html", "static/*"],
        "HumSpectra.mass_spectra.pipeline.db": ["schema.sql", "migrations/*.sql"],
        "HumSpectra.mass_spectra.brutto": ["element_table.csv"],
    },
    include_package_data=True,
    classifiers=[ 
        "Programming Language :: Python :: 3"
    ],
    python_requires='>=3.11',  
    entry_points={
        "console_scripts": [
            "humspectra-ms=HumSpectra.mass_spectra.pipeline.cli:main",
        ],
    },
    install_requires=[
        "numpy>=1.2.0",
        "scipy",
        "pandas",
        "pydantic>=2.0",
        "matplotlib",
        "seaborn",
        "transliterate",
        "setuptools",
        "openpyxl",
        "frozendict",
        "plotly",
        "pyopenms",
        "statsmodels",
        "fastapi>=0.110",
        "uvicorn>=0.27",
        "jinja2>=3.1",
    ],
)
