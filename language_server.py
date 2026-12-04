"""Dependency-free Language Server Protocol implementation for U-Ray."""

import json
import re
import sys
import traceback

from errors import URayError
from formatter import format_source
from interpreter import Interpreter
from parser import parse
from repl_completion import completion_candidates
from typechecker import StaticChecker


_LOCATION_PATTERNS = (
    re.compile(r"\bв\s+(\d+):(\d+)\b"),
    re.compile(r"\(строка\s+(\d+):(\d+)\)"),
)
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_LOCAL_DECLARATION = re.compile(
    r"^\s*(?:func|type|import)\s+([A-Za-z_]\w*)"
    r"|^\s*([A-Za-z_]\w*)\s*=",
    re.MULTILINE,
)

_HOVER = {
    "nn.tensor": (
        "nn.tensor(data[, requires_grad])",
        "Создаёт тензор для вычислительного графа autodiff.",
    ),
    "nn.parameter": (
        "nn.parameter(data)",
        "Создаёт обучаемый параметр для autodiff.",
    ),
    "nn.matmul": (
        "nn.matmul(a, b)",
        "Матричное умножение для обычных тензоров и autodiff.",
    ),
    "nn.backward": (
        "nn.backward(loss)",
        "Вычисляет градиенты по графу от заданной функции потерь.",
    ),
    "nn.mlp": (
        "nn.mlp(sizes[, activation[, output_activation]])",
        "Создаёт полносвязную сеть с указанными размерами слоёв.",
    ),
    "nn.train": (
        "nn.train(model, X, Y, epochs, lr[, ...])",
        "Обучает MLP; принимает loss, optimizer, прогресс и validation options.",
    ),
    "nn.train_layers": (
        "nn.train_layers(model, X, Y, epochs, lr, batch_size[, ...])",
        "Обучает последовательную/autodiff-модель, включая CNN и Transformer.",
    ),
    "nn.evaluate": (
        "nn.evaluate(model, X, Y, loss)",
        "Вычисляет средний loss и accuracy модели.",
    ),
    "nn.dataloader": (
        "nn.dataloader(X, Y, batch_size[, shuffle[, seed[, drop_last[, transforms]]]])",
        "Создаёт потоковый загрузчик мини-батчей с опциональными ленивыми преобразованиями.",
    ),
    "nn.split": (
        "nn.split(X, Y[, validation_ratio[, test_ratio[, seed[, shuffle]]]])",
        "Детерминированно разделяет набор на train, validation и test.",
    ),
    "nn.load_mnist": (
        "nn.load_mnist(directory[, download])",
        "Загружает MNIST из IDX-файлов; по умолчанию работает офлайн.",
    ),
    "nn.load_csv": (
        "nn.load_csv(path, label_column[, test_ratio[, seed[, normalize[, one_hot[, header]]]]])",
        "Загружает числовой CSV-набор и возвращает train/test части.",
    ),
    "nn.sequential": (
        "nn.sequential(layers)",
        "Создаёт модель из последовательности слоёв U-Ray.",
    ),
    "nn.conv2d_layer": (
        "nn.conv2d_layer(in_channels, out_channels, kernel_size[, stride[, padding]])",
        "Добавляет обучаемый свёрточный слой.",
    ),
    "nn.transformer_block": (
        "nn.transformer_block(embed_dim, heads, hidden_dim, dropout, causal)",
        "Создаёт pre-LayerNorm Transformer-блок с attention и residual-связями.",
    ),
    "nn.save_layers": (
        "nn.save_layers(model, path)",
        "Сохраняет последовательную модель и её параметры в JSON.",
    ),
    "nn.load_layers": (
        "nn.load_layers(path)",
        "Загружает последовательную модель из JSON.",
    ),
    "len": ("len(value)", "Возвращает длину строки, списка, словаря или загрузчика."),
    "range": ("range(stop) или range(start, stop[, step])", "Создаёт последовательность целых чисел."),
    "print": ("print(value, ...)", "Выводит значения в стандартный вывод."),
}

_KEYWORD_HOVER = {
    "func": "Объявляет функцию: `func имя(аргументы) { ... }`.",
    "type": "Объявляет пользовательский тип структуры.",
    "match": "Сопоставляет значение с вариантами и может деструктурировать структуры.",
    "import": "Импортирует встроенный модуль или файл `.ur`.",
    "for": "Итерирует по коллекции: `for item in values { ... }`.",
    "try": "Начинает блок обработки ошибки; продолжение задаётся через `catch`.",
}


def _line_offsets(source):
    lines = source.splitlines(keepends=True)
    if not lines or (source.endswith("\n") or source.endswith("\r")):
        lines.append("")
    return lines


def _utf16_to_python_index(line, character):
    """Convert an LSP UTF-16 column to a Python string offset."""
    remaining = max(0, character)
    index = 0
    for char in line:
        units = len(char.encode("utf-16-le")) // 2
        if remaining < units:
            break
        remaining -= units
        index += 1
    return index


def _python_to_utf16_column(line, column):
    return len(line[:max(0, column)].encode("utf-16-le")) // 2


def _location_from_message(message):
    for pattern in _LOCATION_PATTERNS:
        match = pattern.search(message)
        if match:
            return int(match.group(1)), int(match.group(2))
    return 1, 1


def _diagnostic_range(source, line_number, column_number):
    lines = _line_offsets(source)
    line_index = min(max(0, line_number - 1), len(lines) - 1)
    line = lines[line_index].rstrip("\r\n")
    python_column = min(max(0, column_number - 1), len(line))
    start = _python_to_utf16_column(line, python_column)
    end = min(start + 1, len(line.encode("utf-16-le")) // 2)
    return {
        "start": {"line": line_index, "character": start},
        "end": {"line": line_index, "character": end},
    }


def collect_diagnostics(source):
    """Return syntax and conservative static shape diagnostics for a document."""
    try:
        program = parse(source)
        StaticChecker().check(program)
        return []
    except URayError as error:
        messages = str(error).splitlines() or [str(error)]
    except Exception:
        return [{
            "range": _diagnostic_range(source, 1, 1),
            "severity": 1,
            "source": "U-Ray",
            "message": "Внутренняя ошибка анализатора U-Ray; подробности доступны в журнале сервера.",
        }]

    diagnostics = []
    for message in messages:
        line, column = _location_from_message(message)
        diagnostics.append({
            "range": _diagnostic_range(source, line, column),
            "severity": 1,
            "source": "U-Ray",
            "message": message,
        })
    return diagnostics


def _word_at(source, line_number, utf16_column):
    lines = _line_offsets(source)
    if line_number < 0 or line_number >= len(lines):
        return None
    line = lines[line_number].rstrip("\r\n")
    index = _utf16_to_python_index(line, utf16_column)
    for match in _IDENTIFIER.finditer(line):
        if match.start() <= index <= match.end():
            return match.group(), match.start(), match.end()
    return None


class UraiLanguageServer:
    def __init__(self):
        self.documents = {}
        self.interpreter = Interpreter()
        self.shutdown_requested = False

    def _publish_diagnostics(self, uri):
        document = self.documents.get(uri)
        text = document["text"] if document else ""
        self._notify("textDocument/publishDiagnostics", {
            "uri": uri,
            "version": document["version"] if document else None,
            "diagnostics": collect_diagnostics(text),
        })

    def _notify(self, method, params):
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _completion(self, params):
        document = self.documents.get(
            params["textDocument"]["uri"], {"text": ""}
        )
        source = document["text"]
        position = params["position"]
        lines = _line_offsets(source)
        line_index = position.get("line", 0)
        if line_index < 0 or line_index >= len(lines):
            return {"isIncomplete": False, "items": []}
        line = lines[line_index].rstrip("\r\n")
        cursor = _utf16_to_python_index(
            line, position.get("character", 0)
        )
        before = line[:cursor]
        member_match = re.search(
            r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.([A-Za-z_]\w*)?$",
            before,
        )
        if member_match:
            typed_prefix = member_match.group(2) or ""
            candidates = completion_candidates(
                member_match.group(1) + "." + typed_prefix,
                self.interpreter,
            )
            replacement_start = member_match.start(2) \
                if member_match.group(2) is not None else cursor
            prefix = typed_prefix
        else:
            prefix_match = re.search(r"[A-Za-z_]\w*$", before)
            prefix = prefix_match.group() if prefix_match else ""
            replacement_start = prefix_match.start() if prefix_match else cursor
            candidates = completion_candidates(prefix, self.interpreter)
            declared = {
                first or second
                for first, second in _LOCAL_DECLARATION.findall(source)
                if first or second
            }
            candidates = sorted(set(candidates) | {
                name for name in declared if name.startswith(prefix)
            })

        start_character = _python_to_utf16_column(line, replacement_start)
        end_character = position.get("character", 0)
        items = []
        for candidate in candidates:
            label = candidate.rsplit(".", 1)[-1]
            items.append({
                "label": label,
                "kind": 3 if candidate in _KEYWORD_HOVER else 1,
                "detail": "U-Ray",
                "insertText": label,
                "textEdit": {
                    "range": {
                        "start": {
                            "line": line_index,
                            "character": start_character,
                        },
                        "end": {
                            "line": line_index,
                            "character": end_character,
                        },
                    },
                    "newText": label,
                },
            })
        return {"isIncomplete": False, "items": items}

    def _hover(self, params):
        uri = params["textDocument"]["uri"]
        document = self.documents.get(uri)
        if not document:
            return None
        position = params["position"]
        word = _word_at(
            document["text"],
            position.get("line", 0),
            position.get("character", 0),
        )
        if not word:
            return None
        name, start, end = word
        description = _HOVER.get(name)
        if description:
            signature, explanation = description
            value = f"```uray\n{signature}\n```\n\n{explanation}"
        elif name in _KEYWORD_HOVER:
            value = f"**`{name}`** — {_KEYWORD_HOVER[name]}"
        elif name.startswith("nn."):
            value = f"Встроенный API U-Ray: `{name}`."
        else:
            return None
        line = _line_offsets(document["text"])[position.get("line", 0)].rstrip(
            "\r\n"
        )
        range_value = {
            "start": {
                "line": position.get("line", 0),
                "character": _python_to_utf16_column(line, start),
            },
            "end": {
                "line": position.get("line", 0),
                "character": _python_to_utf16_column(line, end),
            },
        }
        return {
            "contents": {"kind": "markdown", "value": value},
            "range": range_value,
        }

    def _format(self, params):
        document = self.documents.get(
            params["textDocument"]["uri"], {"text": ""}
        )
        source = document["text"]
        formatted = format_source(source)
        if formatted == source:
            return []
        lines = _line_offsets(source)
        end_line = len(lines) - 1
        end_text = lines[-1].rstrip("\r\n")
        return [{
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {
                    "line": end_line,
                    "character": _python_to_utf16_column(
                        end_text, len(end_text)
                    ),
                },
            },
            "newText": formatted,
        }]

    def dispatch(self, message):
        method = message.get("method")
        params = message.get("params", {})
        request_id = message.get("id")
        if method == "initialize":
            return {
                "capabilities": {
                    "textDocumentSync": 1,
                    "completionProvider": {"triggerCharacters": ["."]},
                    "hoverProvider": True,
                    "documentFormattingProvider": True,
                },
                "serverInfo": {"name": "U-Ray Language Server", "version": "0.1.0"},
            }
        if method == "initialized":
            return None
        if method == "textDocument/didOpen":
            document = params["textDocument"]
            self.documents[document["uri"]] = {
                "text": document.get("text", ""),
                "version": document.get("version", 0),
            }
            self._publish_diagnostics(document["uri"])
            return None
        if method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            changes = params.get("contentChanges", [])
            if changes:
                self.documents[uri] = {
                    "text": changes[-1].get("text", ""),
                    "version": params["textDocument"].get("version", 0),
                }
                self._publish_diagnostics(uri)
            return None
        if method == "textDocument/didSave":
            self._publish_diagnostics(params["textDocument"]["uri"])
            return None
        if method == "textDocument/didClose":
            uri = params["textDocument"]["uri"]
            self.documents.pop(uri, None)
            self._notify("textDocument/publishDiagnostics", {
                "uri": uri, "diagnostics": [],
            })
            return None
        if method == "textDocument/completion":
            return self._completion(params)
        if method == "textDocument/hover":
            return self._hover(params)
        if method == "textDocument/formatting":
            return self._format(params)
        if method == "shutdown":
            self.shutdown_requested = True
            return None
        if method == "exit":
            raise SystemExit(0)
        if request_id is not None:
            self._write({
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
        return None

    @staticmethod
    def _write(message):
        body = json.dumps(
            message, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        sys.stdout.buffer.write(header + body)
        sys.stdout.buffer.flush()

    def serve(self):
        stream = sys.stdin.buffer
        while True:
            headers = {}
            while True:
                line = stream.readline()
                if not line:
                    return
                if line in (b"\r\n", b"\n"):
                    break
                try:
                    key, value = line.decode("ascii").split(":", 1)
                    headers[key.strip().lower()] = value.strip()
                except (UnicodeDecodeError, ValueError):
                    headers = {}
                    break
            length = headers.get("content-length")
            if length is None:
                continue
            try:
                body = stream.read(int(length))
                message = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                self._write({
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                })
                continue
            try:
                result = self.dispatch(message)
                if "id" in message:
                    self._write({
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "result": result,
                    })
            except SystemExit:
                return
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                if "id" in message:
                    self._write({
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {
                            "code": -32603,
                            "message": str(error) or "Internal server error",
                        },
                    })


def main():
    UraiLanguageServer().serve()


if __name__ == "__main__":
    main()
