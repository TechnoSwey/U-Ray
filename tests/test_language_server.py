import json
import subprocess
import sys
import unittest
from pathlib import Path

from language_server import UraiLanguageServer, collect_diagnostics


ROOT = Path(__file__).resolve().parents[1]


def _frame(message):
    body = json.dumps(
        message, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _read_frames(data):
    messages = []
    remaining = data
    while remaining:
        boundary = remaining.find(b"\r\n\r\n")
        if boundary < 0:
            raise AssertionError("incomplete JSON-RPC header")
        header = remaining[:boundary].decode("ascii")
        length = int(
            next(
                line.split(":", 1)[1].strip()
                for line in header.split("\r\n")
                if line.lower().startswith("content-length:")
            )
        )
        start = boundary + 4
        end = start + length
        messages.append(json.loads(remaining[start:end].decode("utf-8")))
        remaining = remaining[end:]
    return messages


class LanguageServerTests(unittest.TestCase):
    def test_diagnostics_cover_syntax_and_static_shapes(self):
        self.assertEqual(
            collect_diagnostics(
                'import nn\nmodel = nn.mlp([2, 3, 1], "relu", "sigmoid")\n'
            ),
            [],
        )
        syntax = collect_diagnostics("print(\n")
        self.assertTrue(syntax)
        self.assertEqual(syntax[0]["source"], "U-Ray")
        self.assertEqual(syntax[0]["severity"], 1)

        static = collect_diagnostics(
            "import nn\n"
            "layer = nn.dense(2, 1)\n"
            "nn.forward(layer, [1.0])\n"
        )
        self.assertTrue(static)
        self.assertIn("размера", static[0]["message"])
        self.assertEqual(static[0]["range"]["start"]["line"], 2)

    def test_completion_local_names_module_members_and_hover(self):
        server = UraiLanguageServer()
        uri = "file:///tmp/example.ur"
        server.documents[uri] = {
            "text": "my_model = 1\nnn.",
            "version": 1,
        }
        completions = server._completion({
            "textDocument": {"uri": uri},
            "position": {"line": 1, "character": 3},
        })
        labels = {item["label"] for item in completions["items"]}
        self.assertIn("train", labels)
        self.assertIn("split", labels)

        server.documents[uri]["text"] = "my_model = 1\nmy_"
        local = server._completion({
            "textDocument": {"uri": uri},
            "position": {"line": 1, "character": 3},
        })
        self.assertIn("my_model", {item["label"] for item in local["items"]})

        server.documents[uri]["text"] = 'print("😀")\nnn.train(model, X, Y, 1, 0.1)'
        hover = server._hover({
            "textDocument": {"uri": uri},
            "position": {"line": 1, "character": 4},
        })
        self.assertIn("nn.train(model, X, Y, epochs, lr", hover["contents"]["value"])
        self.assertEqual(hover["range"]["start"]["character"], 0)
        self.assertEqual(hover["range"]["end"]["character"], 8)

    def test_formatting_returns_full_document_edit(self):
        server = UraiLanguageServer()
        uri = "file:///tmp/format.ur"
        server.documents[uri] = {
            "text": "x=1\nprint( x )\n",
            "version": 1,
        }
        edits = server._format({
            "textDocument": {"uri": uri},
            "options": {"tabSize": 4, "insertSpaces": True},
        })
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["range"]["start"], {"line": 0, "character": 0})
        self.assertIn("x = 1", edits[0]["newText"])

    def test_stdio_json_rpc_handshake_notifications_and_requests(self):
        uri = "file:///tmp/lsp.ur"
        messages = [
            {
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"capabilities": {}},
            },
            {
                "jsonrpc": "2.0", "method": "initialized", "params": {},
            },
            {
                "jsonrpc": "2.0", "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": uri, "languageId": "uray", "version": 1,
                        "text": "import nn\nnn.",
                    },
                },
            },
            {
                "jsonrpc": "2.0", "id": 2,
                "method": "textDocument/completion",
                "params": {
                    "textDocument": {"uri": uri},
                    "position": {"line": 1, "character": 3},
                },
            },
            {
                "jsonrpc": "2.0", "method": "textDocument/didChange",
                "params": {
                    "textDocument": {"uri": uri, "version": 2},
                    "contentChanges": [{
                        "text": "import nn\nnn.train(model, X, Y, 1, 0.1)",
                    }],
                },
            },
            {
                "jsonrpc": "2.0", "id": 3, "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": uri},
                    "position": {"line": 1, "character": 4},
                },
            },
            {
                "jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": {},
            },
            {"jsonrpc": "2.0", "method": "exit", "params": {}},
        ]
        process = subprocess.run(
            [sys.executable, str(ROOT / "language_server.py")],
            input=b"".join(_frame(message) for message in messages),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=ROOT,
            timeout=15,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stderr.decode("utf-8"))
        responses = _read_frames(process.stdout)
        by_id = {
            message["id"]: message
            for message in responses
            if "id" in message
        }
        self.assertIn("textDocumentSync", by_id[1]["result"]["capabilities"])
        self.assertIn("textDocument/publishDiagnostics", {
            message.get("method") for message in responses
        })
        completion_labels = {
            item["label"] for item in by_id[2]["result"]["items"]
        }
        self.assertIn("train", completion_labels)
        self.assertIn("Обучает MLP", by_id[3]["result"]["contents"]["value"])
        self.assertIsNone(by_id[4]["result"])


if __name__ == "__main__":
    unittest.main()
