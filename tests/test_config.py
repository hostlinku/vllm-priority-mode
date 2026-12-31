import unittest
from pathlib import Path

from vllm_priority.config import build_serve_command, load_config


class ConfigTests(unittest.TestCase):
    def test_priority_config_builds_a_safe_argument_list(self):
        config = load_config(Path("configs/priority.json"))
        command = build_serve_command(config)
        self.assertEqual(command[:3], ["python", "-m", "vllm.entrypoints.openai.api_server"])
        self.assertIn("--enable-prefix-caching", command)
        self.assertEqual(command[command.index("--max-num-seqs") + 1], "32")
        self.assertEqual(command[command.index("--max-model-len") + 1], "131072")

    def test_baseline_disables_prefix_caching(self):
        command = build_serve_command(load_config(Path("configs/baseline.json")))
        self.assertIn("--no-enable-prefix-caching", command)

    def test_unknown_fields_and_invalid_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown config fields"):
            load_config(Path("tests/fixtures/unknown.json"))
        with self.assertRaisesRegex(ValueError, "gpu_memory_utilization"):
            load_config(Path("tests/fixtures/invalid.json"))


if __name__ == "__main__":
    unittest.main()
