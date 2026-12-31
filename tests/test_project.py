import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                        
from src.generate_data import make_dataset
from src.pipeline import load_dataset
from src.train import train

class AquaGuardTests(unittest.TestCase):
    def test_generator_is_reproducible(self):
        self.assertTrue(make_dataset(200, 7).equals(make_dataset(200, 7)))

    def test_generator_has_both_classes(self):
        self.assertEqual(set(make_dataset(500, 12)["label"]), {"safe", "unsafe"})

    def test_generator_rejects_too_few_rows(self):
        with self.assertRaises(ValueError):
            make_dataset(50)

    def test_loader_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            path.write_text("x,y\\n1,2\\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_training_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "water.csv"
            make_dataset(600, 21).to_csv(data_path, index=False)
            result = train(data_path, root)
            self.assertIn(result["selected_model"], {"logistic_regression", "random_forest"})
            self.assertTrue((root / "models" / "aquaguard_classifier.joblib").is_file())
            self.assertTrue((root / "models" / "aquaguard_anomaly_detector.joblib").is_file())
            self.assertTrue((root / "reports" / "metrics.json").is_file())

if __name__ == "__main__":
    unittest.main()
