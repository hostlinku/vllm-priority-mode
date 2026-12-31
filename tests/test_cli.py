import contextlib
import io
import os
import unittest
from unittest.mock import patch

from vllm_priority.cli import main


class CliTests(unittest.TestCase):
    def test_serve_dry_run_needs_no_gpu(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = main(["serve", "--config", "configs/priority.json", "--dry-run"])
        self.assertEqual(result, 0)
        self.assertIn("vllm.entrypoints.openai.api_server", output.getvalue())

    def test_benchmark_dry_run_needs_no_network_or_key(self):
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(output):
            result = main(["benchmark", "--model", "example", "--dry-run"])
        self.assertEqual(result, 0)
        self.assertIn('"network": false', output.getvalue())
        self.assertIn('"model": "example"', output.getvalue())


if __name__ == "__main__":
    unittest.main()
