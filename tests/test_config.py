import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from haunted.config import ConfigurationError, load_config, load_map


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"


class ConfigTests(unittest.TestCase):
    def test_checked_in_config_and_map(self):
        config = load_config(BASE_CONFIG)
        self.assertGreater(config.max_steps, 0)
        self.assertEqual(len(config.grid.positions("S")), 1)
        self.assertEqual(len(config.grid.positions("E")), 1)
        self.assertEqual(len(config.grid.positions("C")), 1)
        self.assertTrue(config.grid.positions("G"))
        self.assertEqual(len(config.grid.digest), 64)
        self.assertTrue(set(config.evaluation.training_seeds).isdisjoint(config.evaluation.pilot_seeds))

    def test_map_path_is_relative_to_config(self):
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "sandbox.json"
            config_data = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
            config_data["map"]["path"] = "sample.txt"
            config_path.write_text(json.dumps(config_data), encoding="utf-8")
            config_path.with_name("sample.txt").write_text("#####\n#SCE#\n#####", encoding="utf-8")
            self.assertEqual(load_config(config_path).grid.positions("C"), ((1, 2),))

    def test_rejects_overlapping_training_and_pilot_seeds(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad_seeds.json"
            data = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
            data["evaluation"]["pilot_seeds"] = data["evaluation"]["training_seeds"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigurationError, "seeds must be disjoint"):
                load_config(path)

    def test_rejects_invalid_maps(self):
        bad_maps = {
            "map must be a nonempty rectangle": "#####\n#SCE#\n####",
            "unknown tiles": "#####\n#S?E#\n##C##",
            "exactly one start and one exit": "######\n#SSCE#\n######",
            "exit needs a route": "#######\n#SC#E##\n#######",
            "each collectible needs a safe route": "#######\n#SE#C##\n#######",
            "without crossing the exit": "#####\n#SEC#\n#####",
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.txt"
            for message, text in bad_maps.items():
                with self.subTest(message=message):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ConfigurationError, message):
                        load_map(path, "invalid")


if __name__ == "__main__":
    unittest.main()
