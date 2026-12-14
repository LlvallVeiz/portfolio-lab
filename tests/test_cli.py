import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from portfolio_lab.cli import main


def run_cli(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(argv)
    return code, buf.getvalue()


class TestCli(unittest.TestCase):
    def test_generate_metrics_frontier_rebalance_smoke(self):
        for argv, needle in [
            (["generate", "--days", "60"], "US_EQ"),
            (["metrics", "--days", "120"], "Sharpe ratio"),
            (["metrics", "--days", "120", "--weights", "0.4,0.1,0.2,0.1,0.1,0.1"],
             "VaR 99%"),
            (["frontier", "--days", "120", "--samples", "500"], "GMV"),
            (["rebalance", "--days", "120", "--every", "21"], "Drift"),
        ]:
            code, out = run_cli(argv)
            self.assertEqual(code, 0, argv)
            self.assertIn(needle, out, argv)

    def test_generate_csv_and_plot_to_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "prices.csv"
            code, _ = run_cli(["generate", "--days", "30",
                               "--output", str(csv_path)])
            self.assertEqual(code, 0)
            lines = csv_path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 32)  # header + day 0..30
            self.assertTrue(lines[0].startswith("day,US_EQ"))

            code, out = run_cli(["plot", "--days", "120", "--samples", "500",
                                 "--out-dir", tmp])
            self.assertEqual(code, 0)
            for name in ("frontier.png", "equity_drawdown.png"):
                png = Path(tmp) / name
                self.assertTrue(png.exists(), name)
                self.assertGreater(png.stat().st_size, 1000, name)
            self.assertIn("frontier.png", out)

    def test_bad_weights_rejected(self):
        with self.assertRaises(SystemExit):
            run_cli(["metrics", "--weights", "0.5,0.5"])


if __name__ == "__main__":
    unittest.main()
