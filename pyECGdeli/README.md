# build_features.py Usage

## Overview
`build_features.py` does the following:
1. Reads raw ECG directly from XML (`StripData`) in memory.
2. Runs preprocessing and feature extraction with the same pipeline used in the first 35 lines of `test.py`.
3. Writes a `<record>.txt` feature file that is directly readable by `dbtools.loadgirtxt`.
4. Sets missing, invalid, or failed features (`NaN`, `Inf`, extraction failure) to `0`.
5. Converts XML digital values to `uV` using XML `Resolution`, and keeps output amplitude features in `uV`.

## Prerequisites
- Python 3 is installed and available.
- Run commands from the project root directory (where `build_features.py` is located).

## Basic Usage

```powershell
python build_features.py --input-dir data
```

Notes:
- By default, it recursively scans all `.xml` files under `data`.
- By default, output is written next to each record as `<record>.txt`.

## Common Arguments
- `--input-dir`: Input directory containing XML files. Default is `data`.
- `--output-dir`: Optional output directory. If set, files are written with preserved relative structure.
- `--no-recursive`: Scan only the top level of the input directory.

## Examples
Write output to a separate folder:

```powershell
python build_features.py --input-dir data --output-dir data_feature_txt
```

Top-level scan only:

```powershell
python build_features.py --input-dir data --no-recursive
```

## Output Format (`loadgirtxt` compatible)
Each `<record>.txt` is a Python dictionary string containing at least:
- `conclusion` (defaults to an empty list)
- All feature keys in `dbtools.feature_keys` (float values)

Example read:

```python
from dbtools import loadgirtxt
conclusion, MeasureValue = loadgirtxt(r"data/1000183_20205_2_0")
```

## Failure Handling
- If feature extraction fails for a record, the script still writes a full-zero `.txt` for that record (with all `dbtools.feature_keys`).
- The script continues processing remaining records instead of stopping on one failure.
