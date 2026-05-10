from setuptools import setup, find_packages

setup(
    name="grpo-securegen",
    version="0.1.0",
    description="GRPO-based RL training for secure C code generation",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "peft>=0.10.0",
        "accelerate>=0.28.0",
        "bitsandbytes>=0.43.0",
        "trl>=0.8.0",
        "datasets>=2.18.0",
        "chromadb>=0.4.22",
        "sentence-transformers>=2.6.0",
        "wandb>=0.16.0",
        "pyyaml>=6.0",
        "omegaconf>=2.3.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "tqdm>=4.65.0",
    ],
)
