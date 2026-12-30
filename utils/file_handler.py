import csv

import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    """Reads a CSV (comma, semicolon or tab), Excel or JSON file."""
    extension = path.rsplit(".", 1)[-1].lower()
    if extension == "csv":
        df = _read_csv(path)
    elif extension == "xlsx":
        df = _read_excel(path)
    elif extension == "json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file format: .{extension}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _read_excel(path: str) -> pd.DataFrame:
    """One table that is spread over sheets with the same columns (one per year, for example) is read as a whole."""
    sheets = [sheet for sheet in pd.read_excel(path, sheet_name=None).values() if not sheet.empty]
    if not sheets:
        return pd.read_excel(path)
    same = [sheet for sheet in sheets if list(sheet.columns) == list(sheets[0].columns)]
    return pd.concat(same, ignore_index=True) if len(same) > 1 else sheets[0]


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
