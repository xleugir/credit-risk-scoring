import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from credit_risk.costs import Errors, count_errors
from credit_risk.data import AUDIT, INPUTS, MAGIC, TARGET, obtain, unpack


def make_zip(*names, payload=MAGIC + b"example"):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, payload)
    return buffer.getvalue()


class StarterTests(unittest.TestCase):
    def test_feature_contract(self):
        self.assertEqual(len(set(INPUTS)), 19)
        self.assertFalse(set(INPUTS) & {"ID", TARGET, *AUDIT})

    def test_manual_zip_and_cached_workbook(self):
        with TemporaryDirectory() as folder, patch("credit_risk.data.urlopen") as web:
            base = Path(folder)
            (base / "uci350.zip").write_bytes(make_zip("folder/example.xls", "notes.txt"))
            self.assertEqual(obtain(base).read_bytes(), MAGIC + b"example")
            self.assertEqual(obtain(base), base / "uci350.xls")
            web.assert_not_called()

    def test_download_mock(self):
        with TemporaryDirectory() as folder, patch("credit_risk.data.urlopen") as web:
            web.return_value = BytesIO(make_zip("source.xls"))
            self.assertEqual(obtain(Path(folder)).read_bytes(), MAGIC + b"example")

    def test_ambiguous_zip(self):
        with self.assertRaises(ValueError):
            unpack(make_zip("a.xls", "b.xls"))

    def test_invalid_payload(self):
        with self.assertRaises(ValueError):
            unpack(make_zip("a.xls", payload=b"html"))

    def test_wrong_extension(self):
        with self.assertRaises(ValueError):
            unpack(make_zip("only.xlsx"))

    def test_error_types_and_boundary(self):
        errors = count_errors([0, 0, 1, 1], [0.1, 0.5, 0.3, 0.9], 0.5)
        self.assertEqual(errors, Errors(1, 1, 4))
        self.assertEqual(errors.cost(), 6)

    def test_missed_defaults(self):
        self.assertEqual(count_errors([1, 1], [0.1, 0.2], 0.5).cost(), 10)

    def test_false_alarm(self):
        self.assertEqual(count_errors([0], [0.4], 0.2).cost(), 1)

    def test_invalid_inputs(self):
        for y, p in [([], []), ([1], []), ([0], [float("nan")]), ([2], [0.4])]:
            with self.assertRaises(ValueError):
                count_errors(y, p, 0.5)

    def test_invalid_cost(self):
        with self.assertRaises(ValueError):
            Errors(1, 1, 2).cost(fn_cost=-1)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            count_errors([0], [0.2], 1.1)
