import compileall
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RepositoryPolicyTest(unittest.TestCase):
    def test_python_sources_compile(self):
        self.assertTrue(compileall.compile_dir(ROOT, quiet=1))

    def test_no_restricted_artifacts(self):
        blocked = {
            ".csv", ".tsv", ".parquet", ".geojson", ".pt", ".pth", ".ckpt",
            ".pkl", ".pickle", ".npz", ".npy", ".pdf", ".log", ".err", ".out",
        }
        found = [
            str(path.relative_to(ROOT))
            for path in ROOT.rglob("*")
            if path.is_file() and path.suffix.lower() in blocked
        ]
        self.assertEqual(found, [])

    def test_no_machine_or_study_specific_markers(self):
        markers = (
            "/home/" + "xiaoyuzh",
            "sens" + "2025597",
            "P1307" + "_",
            "daily_panel_" + "2020",
            "individual_diag_" + "day",
            "node_mappings_" + "2020",
        )
        suffixes = {".py", ".md", ".txt", ".yml", ".yaml", ".cff"}
        hits = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            for marker in markers:
                if marker in text:
                    hits.append(f"{path.relative_to(ROOT)}: {marker}")
        self.assertEqual(hits, [])

    def test_no_large_files(self):
        found = [
            str(path.relative_to(ROOT))
            for path in ROOT.rglob("*")
            if path.is_file() and path.stat().st_size > 1 * 1024 * 1024
        ]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
