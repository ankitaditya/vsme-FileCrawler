from setuptools import setup, find_packages
from pathlib import Path

# Read version from package
exec(Path("vsme_file_crawler/__version__.py").read_text())

# Read long description
long_description = Path("README.md").read_text(encoding="utf-8")

# Core dependencies (minimal)
CORE_DEPS = [
    "pydantic>=2.12.0",
    "pydantic-settings>=2.12.0",
    "python-dotenv>=1.2.0",
    "PyYAML>=6.0.0",
    "requests>=2.32.5",
    "python-dateutil>=2.9.0",
    "pandas>=2.3.3",
    "regex>=2025.1.0",
    "urllib3>=2.0.0",
    "anyio>=4.11.0",
    "httpx>=0.28.1",
    "python-docx>=0.8.11",
    "openpyxl>=3.0.0",
]

# Optional feature groups
EXTRAS = {
    "pdf": [
        "pdfplumber>=0.11.8",
        "pdfminer.six>=20221105",
        "pypdfium2>=5.0.0",
    ],
    "audio": [
        "openai-whisper>=20250625",
    ],
    "video": [
        "moviepy==2.2.1",
        "scenedetect>=0.6.7.1",
    ],
    "ocr": [
        "pytesseract>=0.3.13",
        "opencv-python>=4.12.0",
        "Pillow>=10.0.0",
    ],
    "ml": [
        "numpy>=2.0.0",
        "scikit-learn>=1.7.0",
        "scipy>=1.16.0",
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "tiktoken>=0.12.0",
    ],
    "azure": [
        "azure-core>=1.36.0",
        "azure-cosmos>=4.0.0",
        "openai==2.9.0",
    ],
    "api": [
        "fastapi>=0.95.0",
        "uvicorn[standard]>=0.21.0",
        "gunicorn>=20.0.0",
        "python-multipart>=0.0.5",
        "slowapi>=0.1.0",
        "redis>=4.0.0",
    ],
    "dev": [
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
        "black>=23.0.0",
        "pylint>=2.0.0",
        "mypy>=1.0.0",
        "click>=8.0",
    ],
}

# Convenience: all extras
EXTRAS["all"] = sum(EXTRAS.values(), [])

setup(
    # Package metadata
    name="vsme-file-crawler",
    version=__version__,
    description="Universal file crawler with hierarchical chunking and semantic search",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Ankit Aditya",
    author_email="ankit@example.com",
    url="https://github.com/yourorg/vsme-file-crawler",
    license="Apache-2.0",
    
    # Package configuration
    packages=find_packages(exclude=["tests", "examples", "scripts", "docs", "data", "local", "build"]),
    python_requires=">=3.9",
    include_package_data=True,
    
    # Dependencies
    install_requires=CORE_DEPS,
    extras_require=EXTRAS,
    
    # CLI entry points
    entry_points={
        "console_scripts": [
            "vsme-crawl = vsme_file_crawler.cli:crawl_command",
            "vsme-index = vsme_file_crawler.cli:index_command",
            "vsme-search = vsme_file_crawler.cli:search_command",
            "vsme-chat = vsme_file_crawler.cli:chat_command",
        ]
    },
    
    # PyPI classifiers
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Text Processing",
        "Topic :: Scientific/Engineering",
    ],
    keywords="file-parsing pdf-extraction chunking nlp rag embeddings semantic-search",
)
