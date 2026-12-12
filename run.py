"""Run the curated HyperLLMZero implementation from any working directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src/c2c_hsi"))
from main import main

if __name__ == "__main__":
    main()
