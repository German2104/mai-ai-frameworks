"""Load the UCI board corpus and a locally supplied official Hitters table."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
CELLS = tuple(f"{line}-{col}-square" for line in ("top", "middle", "bottom") for col in ("left", "middle", "right"))
SYMBOLS = ("x", "o", "b")
NUMERIC = ("AtBat","Hits","HmRun","Runs","RBI","Walks","Years","CAtBat","CHits","CHmRun","CRuns","CRBI","CWalks","PutOuts","Assists","Errors")
CATEGORICAL = (("League",("A","N")),("Division",("E","W")),("NewLeague",("A","N")))
INDEX_COLUMN = {"rownames", "Unnamed: 0", ""}


def _boards():
    with (DATA / "tic-tac-toe.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != [*CELLS,"class"]:
            raise ValueError("Unexpected UCI Tic-Tac-Toe schema")
        rows = list(reader)
    boards = [tuple(row[pos] for pos in CELLS) for row in rows]
    if len(boards) != 958 or len(set(boards)) != 958 or not all(set(board)<=set(SYMBOLS) for board in boards):
        raise ValueError("Unexpected UCI board corpus")
    X = np.array([[int(cell==symbol) for cell in board for symbol in SYMBOLS] for board in boards], dtype=float)
    y = np.array([{"positive":1,"negative":0}[row["class"]] for row in rows], dtype=int)
    names = [f"{pos}={sym}" for pos in CELLS for sym in SYMBOLS]
    canonical = []
    for board in boards:
        grid = np.asarray(board).reshape(3,3)
        canonical.append(min("".join(variant.ravel()) for k in range(4) for variant in
                             (np.rot90(grid,k),np.fliplr(np.rot90(grid,k)))))
    _, groups = np.unique(canonical,return_inverse=True)
    return X,y,names,groups


def _hitters():
    path = DATA / "hitters.local.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; download the official local Hitters CSV as documented in data/README.md")
    expected = {*NUMERIC,*(k for k,_ in CATEGORICAL),"Salary"}
    X, y = [], []
    with path.open(encoding="utf-8-sig", newline="") as raw:
        reader = csv.DictReader(raw, strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or set(headers)-INDEX_COLUMN != expected:
            raise ValueError("Unexpected Hitters schema")
        count = 0
        for row in reader:
            count += 1
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed Hitters row {reader.line_num}")
            if row["Salary"].strip() in {"", "NA", "NaN"}:
                continue
            values = [float(row[name]) for name in NUMERIC]
            for col, levels in CATEGORICAL:
                if row[col] not in levels:
                    raise ValueError(f"Unexpected {col} category: {row[col]}")
                values += [float(row[col]==level) for level in levels]
            X.append(values)
            y.append(float(row["Salary"]))
    X,y = np.asarray(X,dtype=float),np.asarray(y,dtype=float)
    names = [*NUMERIC,*(f"{name}={level}" for name,levels in CATEGORICAL for level in levels)]
    if count!=322 or X.shape!=(263,len(names)) or y.shape!=(263,) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Expected 322 official Hitters rows with 263 complete, finite observations")
    return X,y,names,None


def load(task):
    """Return X, y, feature_names and grouped board IDs or None for Hitters."""
    if task == "classification":
        return _boards()
    if task == "regression":
        return _hitters()
    raise ValueError("task must be 'classification' or 'regression'")
