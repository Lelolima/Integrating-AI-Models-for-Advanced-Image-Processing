import json
from pathlib import Path
import subprocess
import sys
import unittest

DEMO = Path(__file__).resolve().parents[1] / "demo_offline.py"


class OfflineDemoTest(unittest.TestCase):
    def run_demo(self, *args):
        result = subprocess.run([sys.executable, str(DEMO), *args], check=True,
                                stdout=subprocess.PIPE, text=True)
        return json.loads(result.stdout)

    def test_held_out_fixture_is_evaluated(self):
        result = self.run_demo()
        self.assertEqual(result, {"modo": "baseline_sintetico_offline",
                                  "amostras_sinteticas": 4, "acertos": 4, "abstencoes": 0})

    def test_two_classes_at_user_entrypoint(self):
        self.assertEqual(self.run_demo("--text", "CHAMADO erro")["classe"], "suporte")
        self.assertEqual(self.run_demo("--text", "agenda manutenção")["classe"], "rotina")

    def test_unknown_and_balanced_input_abstain(self):
        for text in ("xyz", "agenda erro", "    "):
            with self.subTest(text=text):
                self.assertIsNone(self.run_demo("--text", text)["classe"])


if __name__ == "__main__":
    unittest.main()
