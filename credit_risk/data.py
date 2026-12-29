"""Download and validate UCI 350 without extracting arbitrary ZIP paths."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
RAW = Path("data/raw")
LIMIT = 20 * 1024 * 1024
MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")
TARGET = "default_next_month"
STATUSES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
INPUTS = ["LIMIT_BAL", *STATUSES, *BILLS, *PAYMENTS]
AUDIT = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]


def unpack(content: bytes) -> bytes:
    if len(content) > LIMIT:
        raise ValueError("Archive too large")
    with ZipFile(BytesIO(content)) as archive:
        sheets = [f for f in archive.infolist() if f.filename.lower().endswith(".xls")]
        if len(sheets) != 1 or sheets[0].file_size > LIMIT:
            raise ValueError("Expected one UCI workbook")
        payload = archive.read(sheets[0])
    if not payload.startswith(MAGIC):
        raise ValueError("Invalid XLS header")
    return payload


def obtain(folder: Path = RAW) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "uci350.xls"
    if path.exists():
        return path
    local = folder / "uci350.zip"
    if local.exists():
        payload = unpack(local.read_bytes())
    else:
        with urlopen(URL, timeout=60) as response:
            payload = unpack(response.read(LIMIT + 1))
    with path.open("xb") as output:
        output.write(payload)
    return path


def load_data(path: Path):
    import pandas as pd

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Workbook SHA-256 differs from the recorded UCI release")
    frame = pd.read_excel(BytesIO(payload), engine="xlrd", header=1)
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    frame = frame.rename(columns={"DEFAULT PAYMENT NEXT MONTH": TARGET})
    validate(frame)
    return frame


def validate(frame):
    from pandas.api.types import is_integer_dtype, is_numeric_dtype

    expected = ["ID", "LIMIT_BAL", *AUDIT, *STATUSES, *BILLS, *PAYMENTS, TARGET]
    if list(frame.columns) != expected or frame.shape != (30_000, len(expected)):
        raise ValueError(f"Unexpected UCI schema or shape: {frame.shape}, {list(frame.columns)}")
    if not is_integer_dtype(frame["ID"]) or not all(map(is_numeric_dtype, frame.dtypes)):
        raise ValueError("Expected integer IDs and numeric columns")
    if frame["ID"].isna().any() or not frame["ID"].is_unique:
        raise ValueError("Missing or repeated ID")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected both binary classes and no missing labels")


def main():
    try:
        path = obtain()
        frame = load_data(path)
    except (OSError, BadZipFile, ValueError) as error:
        raise SystemExit(
            f"{error}\nCheck the UCI file or save the original ZIP as data/raw/uci350.zip."
        ) from error
    print(f"Verified {len(frame)} records and {len(INPUTS) + len(AUDIT)} source features")
    print("Workbook SHA-256", SHA256)


if __name__ == "__main__":
    main()
