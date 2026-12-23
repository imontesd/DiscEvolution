#!/bin/bash
# compress_folder.sh
# Compresses an entire folder into a single .tar.zst archive using multiple cores.
#
# HOW TO USE:
#   1. Change the details in the Slurm job settings.
#   2. Set FOLDER and OUTPUT further down.
#   3. Submit with:  sbatch compress_folder.sh
#
# To extract the archive later:  tar -I zstd -xf <archive>.tar.zst

# ---- Slurm job settings ----
#SBATCH --job-name=/project/def-mbalogh/imontesd/output
#SBATCH --account=def-mbalogh
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/project/def-mbalogh/imontesd/zstd_%j.out
#SBATCH --error=/project/def-mbalogh/imontesd/zstd_%j.err
#SBATCH --mail-user=imontesd@uwaterloo.ca
#SBATCH --mail-type=END,FAIL

# ---- Inputs ----
FOLDER=/project/def-mbalogh/imontesd/output
OUTPUT=/project/def-mbalogh/imontesd/output.tar.zst

# ---- Compression ----
# tar packs the whole folder into a single stream of data.
# The | sends that stream straight into zstd, which compresses it
# (level 10 of 19) using all the cores above and saves it as OUTPUT.
# No uncompressed copy is written to disk along the way.
tar -cf - -C "$(dirname "$FOLDER")" "$(basename "$FOLDER")" | zstd -10 -T$SLURM_CPUS_PER_TASK -o "$OUTPUT"

# ---- Integrity check ----
# Test the archive by decompressing it in memory (nothing is written).
# If it's damaged or incomplete, an error shows up in the log file.
# Check the log before deleting the original folder.
zstd -t "$OUTPUT"








