import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/check_dataset.py"
FIXTURES = ROOT / "tests/fixtures"


class DatasetTests(unittest.TestCase):
    def command(self, path, *args):
        return subprocess.run([sys.executable, str(TOOL), str(path), *args],
                              text=True, capture_output=True, timeout=10)

    def test_normalized_name_and_link_match(self):
        result = self.command(FIXTURES / "synthetic_registry.csv", "--name",
                              "ＳＹＮＴＨＥＴＩＣ_image-labels", "--url",
                              "http://www.EXAMPLE.org:80/catalog/synthetic-vision/?utm_source=test#sample")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("строка 2: нормализованное название, нормализованная ссылка", result.stdout)
        self.assertIn("Это не подтверждает уникальность на всём потоке", result.stdout)

    def test_meaningful_query_parameter_is_preserved(self):
        result = self.command(FIXTURES / "synthetic_registry.csv", "--url",
                              "https://example.org/catalog/download?id=other")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("В переданном файле совпадений", result.stdout)
        self.assertIn("Строк сопоставлено: 3; без сопоставимых полей: 1", result.stdout)

    def test_russian_tsv_headers_and_missing_row(self):
        result = self.command(FIXTURES / "synthetic_registry.tsv", "--name", "ВЫМЫШЛЕННЫЙ набор-б")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("строка 3: нормализованное название", result.stdout)

    def test_incomplete_rows_count_and_no_extra_fields_in_report(self):
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "synthetic.csv"
            registry.write_text("name;url;another column\nA;;SYNTHETIC_NOT_FOR_REPORT\n",
                                encoding="utf-8-sig")
            result = self.command(registry, "--delimiter", "semicolon", "--name", "A", "--url",
                                  "https://example.org/a/")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("сопоставлено частично: 1", result.stdout)
        self.assertNotIn("SYNTHETIC_NOT_FOR_REPORT", result.stdout + result.stderr)

    def test_malformed_input_is_error(self):
        invalid = self.command(FIXTURES / "synthetic_registry.csv", "--url", "file:///local")
        self.assertEqual(invalid.returncode, 2)
        with tempfile.TemporaryDirectory() as temp:
            registry = Path(temp) / "synthetic.csv"
            registry.write_text("name,url\nSynthetic,https://example.org/,extra\n",
                                encoding="utf-8")
            result = self.command(registry, "--name", "Synthetic")
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("совпадений", result.stdout)


class NotebookTests(unittest.TestCase):
    def test_six_notebooks_schema_and_python_cells(self):
        notebooks = sorted(ROOT.glob("labs/*/*.ipynb"))
        self.assertEqual(notebooks,
                         [ROOT / "labs" / f"{i:02}" / f"lab_{i:02}.ipynb" for i in range(1, 6)])
        notebooks.append(ROOT / "conclusions/conclusions.ipynb")
        for notebook in notebooks:
            with self.subTest(notebook=notebook.name):
                data = json.loads(notebook.read_text(encoding="utf-8"))
                self.assertEqual((data["nbformat"], data["nbformat_minor"]), (4, 5))
                self.assertEqual(data["metadata"]["kernelspec"]["name"], "python3")
                seen_ids = set()
                previous = None
                program = []
                for cell in data["cells"]:
                    ident = cell["id"]
                    self.assertRegex(ident, r"^[A-Za-z0-9_-]{1,64}$")
                    self.assertNotIn(ident, seen_ids)
                    seen_ids.add(ident)
                    self.assertIsInstance(cell["metadata"], dict)
                    self.assertTrue(all(isinstance(line, str) for line in cell["source"]))
                    if cell["cell_type"] == "code":
                        self.assertEqual(previous, "markdown")
                        count = cell["execution_count"]
                        self.assertTrue(count is None or type(count) is int and count > 0)
                        self.assertIsInstance(cell["outputs"], list)
                        self.assertFalse(any(out["output_type"] == "error" for out in cell["outputs"]))
                        if count is None:
                            self.assertEqual(cell["outputs"], [])
                        source = "".join(cell["source"])
                        compile(source, str(notebook), "exec")
                        program.append(source)
                    else:
                        self.assertEqual(cell["cell_type"], "markdown")
                    previous = cell["cell_type"]
                self.assertTrue(program)
                if any(cell.get("execution_count") for cell in data["cells"]):
                    self.assertTrue(any("image/png" in out.get("data", {}) for cell in data["cells"]
                                        for out in cell.get("outputs", [])))



if __name__ == "__main__":
    unittest.main()
