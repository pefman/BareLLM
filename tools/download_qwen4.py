#!/usr/bin/env python3
"""
Download Qwen4-35B-A3B models from unsloth/Qwen4-35B-A3B-GGUF.

Usage:
    python3 download_qwen4.py <quant> [--dest DIR]

Examples:
    python3 download_qwen4.py IQ2_XXS           # Smallest (~25 GB)
    python3 download_qwen4.py Q4_K_M            # Good quality (~34 GB)
    python3 download_qwen4.py BF16              # Full precision (~113 GB)

Available quantizations:
    UD-IQ1_M, UD-IQ1_S, UD-IQ2_M, UD-IQ2_S, UD-IQ2_XS, UD-IQ2_XXS,
    UD-IQ3_S, UD-IQ3_XXS, UD-IQ4_NL, UD-IQ4_XS,
    UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_M, UD-Q4_K_S, UD-Q4_K_XL,
    UD-Q5_K_M, UD-Q5_K_S, UD-Q5_K_XL, UD-Q6_K, UD-Q6_K_XL, UD-Q8_K_XL,
    BF16
"""

import argparse
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download, list_repo_files
except ImportError:
    print("Error: huggingface_hub not installed")
    print("Install with: pip install huggingface_hub")
    sys.exit(1)

REPO = "unsloth/Qwen4-35B-A3B-GGUF"

# Quantization sizes (approximate, in GB)
QUANT_SIZES = {
    "UD-IQ1_M": 15,
    "UD-IQ1_S": 18,
    "UD-IQ2_M": 20,
    "UD-IQ2_S": 22,
    "UD-IQ2_XS": 23,
    "UD-IQ2_XXS": 25,
    "UD-IQ3_S": 30,
    "UD-IQ3_XXS": 28,
    "UD-IQ4_NL": 33,
    "UD-IQ4_XS": 32,
    "UD-Q2_K_XL": 22,
    "UD-Q3_K_XL": 28,
    "UD-Q4_K_M": 34,
    "UD-Q4_K_S": 32,
    "UD-Q4_K_XL": 36,
    "UD-Q5_K_M": 40,
    "UD-Q5_K_S": 38,
    "UD-Q5_K_XL": 42,
    "UD-Q6_K": 48,
    "UD-Q6_K_XL": 52,
    "UD-Q8_K_XL": 60,
    "BF16": 113,
}


def get_quant_files(quant: str):
    """Get list of GGUF files for a quantization."""
    # Normalize quant name (handle both "IQ2_XXS" and "UD-IQ2_XXS")
    if not quant.startswith("UD-"):
        quant = f"UD-{quant}"
    
    # List all files in repo
    files = list(list_repo_files(repo_id=REPO, repo_type="model"))
    
    # Filter for this quantization
    quant_files = [f for f in files if f.startswith(quant + "/") and f.endswith(".gguf")]
    
    if not quant_files:
        # Check if BF16 or other special cases
        bf16_files = [f for f in files if "BF16" in f and f.endswith(".gguf")]
        if quant == "BF16" and bf16_files:
            return bf16_files
        raise ValueError(
            f"Quantization '{quant}' not found in {REPO}\n"
            f"Available: {', '.join(sorted(QUANT_SIZES.keys()))}"
        )
    
    return sorted(quant_files)


def download_quant(quant: str, dest: str = "./models"):
    """Download a quantization of Qwen4-35B-A3B."""
    print(f"Fetching file list from {REPO}...")
    
    try:
        files = get_quant_files(quant)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Normalize for display
    quant_display = quant.replace("UD-", "") if quant.startswith("UD-") else quant
    
    print(f"\nQuantization: {quant_display}")
    print(f"Files: {len(files)}")
    for f in files:
        size = QUANT_SIZES.get(quant, QUANT_SIZES.get(f"UD-{quant}", 0))
        if size:
            print(f"  {f} (~{size} GB)")
        else:
            print(f"  {f}")
    
    total_size = sum(QUANT_SIZES.get(quant, QUANT_SIZES.get(f"UD-{quant}", 0)) for _ in files)
    if total_size == 0:
        total_size = len(files) * 30  # Rough estimate
    
    print(f"\nEstimated total download: ~{total_size} GB")
    print(f"Destination: {dest}/{quant_display}/")
    
    response = input("\nProceed with download? [y/N] ")
    if response.lower() != 'y':
        print("Cancelled.")
        sys.exit(0)
    
    local_dir = os.path.join(dest, quant_display)
    os.makedirs(local_dir, exist_ok=True)
    
    print(f"\nDownloading to {local_dir}...")
    
    for i, filename in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {filename}")
        try:
            path = hf_hub_download(
                repo_id=REPO,
                filename=filename,
                local_dir=local_dir,
                repo_type="model",
            )
            size_gb = os.path.getsize(path) / (1024**3)
            print(f"  ✓ Completed: {size_gb:.2f} GB")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            sys.exit(1)
    
    print(f"\n✅ Download complete!")
    print(f"Model location: {local_dir}")
    print(f"\nTo test:")
    print(f"  cd /home/pefman/git/BareLLM")
    print(f"  ./target/release/barellm gen {local_dir}/*.gguf \"Hello\" --max-tokens 10")


def main():
    parser = argparse.ArgumentParser(
        description="Download Qwen4-35B-A3B models from unsloth",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "quant",
        help="Quantization to download (e.g., IQ2_XXS, Q4_K_M, BF16)",
    )
    parser.add_argument(
        "--dest",
        default="./models",
        help="Destination directory (default: ./models)",
    )
    
    args = parser.parse_args()
    download_quant(args.quant, args.dest)


if __name__ == "__main__":
    main()
