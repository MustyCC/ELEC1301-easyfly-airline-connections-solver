Instructions intended for professor.

# EasyFly Airline software suite

This EasyFly software suite requires Python 3.14.
It also requires the following dependencies:

matplotlib >= 3.10.8
numpy >= 2.4.3
openpyxl >= 3.1.5
questionary >= 2.1.1
scipy >= 1.17.1

# Recommended file locations:

Place dataset files (Airlines.csv, Airports.csv, Connections.xlsx) within `./data/`
I.e. create a folder called "data" in the same place as main.py. Place files in the newly-created folder.

Filepath pointer variables are defined in Lines 9-11 in data_parsing.py, and can be modified if required.

# Commands to run program:

## If "uv" package manager installed (recommended):

```
uv run main.py
```

## Otherwise, assuming Python & pip are installed:
1. Create Python virtual environment:
```
python -m venv .venv
```
2. Activate virtual environment:
- Windows (PowerShell): 
```
.venv\Scripts\Activate.ps1
```
- Windows (cmd): 
```
.venv\Scripts\activate.bat
```
- macOS / Linux: 
```
source .venv/bin/activate
```
3. Install dependencies:
```
pip install -r requirements.txt
```
4. Run program:
```
python main.py
```

# Commands to run test suite:

## If "uv" installed (recommended):
```
uv run python -m unittest discover -v
```

## Otherwise, assuming Python is installed:
```
python -m unittest discover -v
```
