from setuptools import setup, find_packages

setup(
    name="reasoning-bench",
    version="0.1.0",
    description="Reproducible frontier AI inference latency and reasoning-token split benchmark.",
    author="@maya (TheMoonlightLabs)",
    packages=find_packages(),
    entry_points={
        "console_scripts": [
            "reasoning-bench=reasoning_bench.cli:main",
        ],
    },
    python_requires=">=3.8",
)
