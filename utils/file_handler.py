import csv

import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    """Reads a CSV (comma, semicolon or tab), Excel or JSON file."""
    extension = path.rsplit(".", 1)[-1].lower()
    if extension == "csv":
        df = _read_csv(path)
    elif extension == "xlsx":
        df = pd.read_excel(path)
    elif extension == "json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file format: .{extension}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _read_csv(path: str) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252"):  # cp1252: files saved by older Excel versions
        try:
            with open(path, encoding=encoding, newline="") as file:
                header = file.readline()
            try:
                separator = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
            except csv.Error:
                separator = ","
            return pd.read_csv(path, encoding=encoding, sep=separator)
        except UnicodeDecodeError:
            continue
    raise ValueError("The text encoding of the file is not supported.")
