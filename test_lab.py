import json
import unittest
from pathlib import Path
from unittest.mock import patch
from lab import validate, request_model

ROOT = Path(__file__).parent / "examples"
SOURCE = json.loads((ROOT / "input.json").read_text())
VALID = json.loads((ROOT / "response.json").read_text())

class ValidationTests(unittest.TestCase):
    def test_accept_and_reject(self):
        self.assertEqual(len(validate(SOURCE, VALID)["criteria"]), 2)
        with self.assertRaises(ValueError): validate(SOURCE, {**VALID,"criteria":[]})
        with self.assertRaises(ValueError): validate(SOURCE, {**VALID,"criteria":[{**VALID["criteria"][0],"quote":"chlorophyll"},VALID["criteria"][1]]})

    def test_model_transport(self):
        with patch("lab.urllib.request.build_opener") as opener:
            manager = opener.return_value.open.return_value
            manager.__enter__.return_value.read.return_value = json.dumps(
                {"choices":[{"message":{"content":json.dumps(VALID)}}]}).encode()
            result = request_model("http://127.0.0.1:11434/v1/chat/completions", "local-test", SOURCE)
            self.assertEqual(result, VALID)
            request = opener.return_value.open.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(body["model"], "local-test")
            self.assertEqual(json.loads(body["messages"][1]["content"]), SOURCE)

    def test_truncated_generation(self):
        with patch("lab.urllib.request.build_opener") as opener:
            manager = opener.return_value.open.return_value
            manager.__enter__.return_value.read.return_value = b'{"choices":[{"finish_reason":"length"}]}'
            with self.assertRaisesRegex(ValueError, "truncated"):
                request_model("http://127.0.0.1:11434/v1/chat/completions", "local-test", SOURCE)
