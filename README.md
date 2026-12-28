# Place of death in South Korea, 2001-2025

Analysis and figure code for a study of place of death using Statistics Korea cause-of-death microdata.

## Data
The microdata are not included. Registered users can obtain them from the Statistics Korea
MicroData Integrated Service (https://mdis.mods.go.kr): cause-of-death statistics, annual data, type A, 2001-2025.
Merge the annual files into one parquet file that keeps the original Korean column names.

## Run
    pip install -r requirements.txt
    DEATHS_PARQUET=/path/to/deaths.parquet python analysis.py results
    python figures.py results figures
