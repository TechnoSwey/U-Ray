const vscode = require("vscode");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

class UraiClient {
  constructor(command, script, cwd, output, diagnostics) {
    this.command = command;
    this.script = script;
    this.cwd = cwd;
    this.output = output;
    this.diagnostics = diagnostics;
    this.process = null;
    this.buffer = Buffer.alloc(0);
    this.nextId = 1;
    this.pending = new Map();
    this.started = false;
    this.disposables = [];
  }

  async start() {
    this.process = spawn(this.command, ["-u", this.script], {
      cwd: this.cwd,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
    });
    this.process.stdout.on("data", (chunk) => this.read(chunk));
    this.process.stderr.on("data", (chunk) => {
      this.output.append(chunk.toString());
    });
    this.process.stdin.on("error", (error) => {
      this.rejectPending(error);
    });
    this.process.on("error", (error) => {
      this.rejectPending(error);
      this.output.appendLine(`Language server process error: ${error.message}`);
      vscode.window.showErrorMessage(
        `U-Ray Language Server could not start: ${error.message}`
      );
    });
    this.process.on("exit", (code, signal) => {
      this.started = false;
      for (const [, pending] of this.pending) {
        pending.reject(new Error("U-Ray Language Server exited"));
      }
      this.pending.clear();
      if (code !== 0 && code !== null) {
        this.output.appendLine(
          `Language server exited with code ${code}${signal ? ` (${signal})` : ""}.`
        );
      }
    });

    try {
      await this.request("initialize", {
        processId: process.pid,
        rootUri: vscode.workspace.workspaceFolders?.[0]?.uri.toString() || null,
        capabilities: {
          textDocument: {
            completion: { completionItem: { snippetSupport: false } },
            hover: { contentFormat: ["markdown", "plaintext"] },
            publishDiagnostics: {},
          },
        },
      });
      this.notify("initialized", {});
      this.started = true;
      this.openDocuments(vscode.workspace.textDocuments);
      this.registerDocumentEvents();
    } catch (error) {
      this.output.appendLine(`Language server initialization failed: ${error.message}`);
      await this.stop();
      throw error;
    }
  }

  registerDocumentEvents() {
    this.disposables.push(
      vscode.workspace.onDidOpenTextDocument((document) => {
        if (document.languageId === "uray") this.openDocument(document);
      }),
      vscode.workspace.onDidChangeTextDocument((event) => {
        if (event.document.languageId !== "uray" || !this.started) return;
        this.notify("textDocument/didChange", {
          textDocument: {
            uri: event.document.uri.toString(),
            version: event.document.version,
          },
          contentChanges: [{ text: event.document.getText() }],
        });
      }),
      vscode.workspace.onDidSaveTextDocument((document) => {
        if (document.languageId === "uray" && this.started) {
          this.notify("textDocument/didSave", {
            textDocument: { uri: document.uri.toString() },
          });
        }
      }),
      vscode.workspace.onDidCloseTextDocument((document) => {
        if (document.languageId === "uray" && this.started) {
          this.notify("textDocument/didClose", {
            textDocument: { uri: document.uri.toString() },
          });
          this.diagnostics.delete(document.uri);
        }
      })
    );
  }

  openDocuments(documents) {
    for (const document of documents) {
      if (document.languageId === "uray") this.openDocument(document);
    }
  }

  openDocument(document) {
    if (!this.started) return;
    this.notify("textDocument/didOpen", {
      textDocument: {
        uri: document.uri.toString(),
        languageId: "uray",
        version: document.version,
        text: document.getText(),
      },
    });
  }

  request(method, params) {
    if (
      !this.process ||
      this.process.killed ||
      this.process.exitCode !== null
    ) {
      return Promise.reject(new Error("U-Ray Language Server is not running"));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.write({ jsonrpc: "2.0", id, method, params });
    });
  }

  notify(method, params) {
    if (!this.process || this.process.killed) return;
    this.write({ jsonrpc: "2.0", method, params });
  }

  write(message) {
    const body = Buffer.from(JSON.stringify(message), "utf8");
    this.process.stdin.write(
      Buffer.concat([
        Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, "ascii"),
        body,
      ])
    );
  }

  read(chunk) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    while (true) {
      const boundary = this.buffer.indexOf("\r\n\r\n");
      if (boundary < 0) return;
      const header = this.buffer.subarray(0, boundary).toString("ascii");
      const match = header.match(/content-length:\s*(\d+)/i);
      if (!match) {
        this.buffer = this.buffer.subarray(boundary + 4);
        continue;
      }
      const length = Number(match[1]);
      const bodyStart = boundary + 4;
      if (this.buffer.length < bodyStart + length) return;
      const body = this.buffer.subarray(bodyStart, bodyStart + length);
      this.buffer = this.buffer.subarray(bodyStart + length);
      let message;
      try {
        message = JSON.parse(body.toString("utf8"));
      } catch (error) {
        this.output.appendLine(`Invalid language-server response: ${error.message}`);
        continue;
      }
      this.handleMessage(message);
    }
  }

  handleMessage(message) {
    if (message.method === "textDocument/publishDiagnostics") {
      const uri = vscode.Uri.parse(message.params.uri);
      const values = (message.params.diagnostics || []).map((item) => {
        const range = new vscode.Range(
          item.range.start.line,
          item.range.start.character,
          item.range.end.line,
          item.range.end.character
        );
        const severity = item.severity === 2
          ? vscode.DiagnosticSeverity.Warning
          : vscode.DiagnosticSeverity.Error;
        const diagnostic = new vscode.Diagnostic(
          range,
          item.message,
          severity
        );
        diagnostic.source = item.source || "U-Ray";
        return diagnostic;
      });
      this.diagnostics.set(uri, values);
      return;
    }
    if (!Object.prototype.hasOwnProperty.call(message, "id")) return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    this.pending.delete(message.id);
    if (message.error) {
      pending.reject(new Error(message.error.message || "LSP request failed"));
    } else {
      pending.resolve(message.result);
    }
  }

  rejectPending(error) {
    for (const [, pending] of this.pending) pending.reject(error);
    this.pending.clear();
  }

  async stop() {
    for (const disposable of this.disposables) disposable.dispose();
    this.disposables = [];
    if (!this.process || this.process.killed) return;
    try {
      await this.request("shutdown", {});
      this.notify("exit", {});
    } catch (_) {
      this.process.kill();
    }
    this.process = null;
    this.started = false;
  }
}

async function findRepositoryRoot() {
  const config = vscode.workspace.getConfiguration("uray.languageServer");
  const configuredPath = config.get("repositoryPath", "").trim();
  const candidates = configuredPath
    ? [configuredPath]
    : (vscode.workspace.workspaceFolders || []).map((folder) => folder.uri.fsPath);
  for (const candidate of candidates) {
    let current = path.resolve(candidate);
    for (let depth = 0; depth < 5; depth += 1) {
      if (
        fs.existsSync(path.join(current, "language_server.py")) &&
        fs.existsSync(path.join(current, "lexer.py"))
      ) {
        return current;
      }
      const parent = path.dirname(current);
      if (parent === current) break;
      current = parent;
    }
  }
  return null;
}

async function startClient(context, diagnostics, output) {
  const root = await findRepositoryRoot();
  if (!root) {
    vscode.window.showWarningMessage(
      "Open the U-Ray repository, or set uray.languageServer.repositoryPath to its folder."
    );
    return null;
  }
  const config = vscode.workspace.getConfiguration("uray.languageServer");
  const python = config.get(
    "python",
    process.platform === "win32" ? "python" : "python3"
  );
  const client = new UraiClient(
    python,
    path.join(root, "language_server.py"),
    root,
    output,
    diagnostics
  );
  await client.start();
  return client;
}

function registerLanguageProviders(context) {
  context.subscriptions.push(
    vscode.languages.registerCompletionItemProvider(
      { language: "uray", scheme: "file" },
      {
        async provideCompletionItems(document, position) {
          try {
            if (!client) return [];
            const response = await client.request("textDocument/completion", {
              textDocument: { uri: document.uri.toString() },
              position: { line: position.line, character: position.character },
            });
            return (response?.items || []).map((item) => {
              const result = new vscode.CompletionItem(
                item.label,
                item.kind === 3
                  ? vscode.CompletionItemKind.Function
                  : vscode.CompletionItemKind.Variable
              );
              result.detail = item.detail;
              result.insertText = item.insertText || item.label;
              if (item.textEdit) {
                result.textEdit = new vscode.TextEdit(
                  new vscode.Range(
                    item.textEdit.range.start.line,
                    item.textEdit.range.start.character,
                    item.textEdit.range.end.line,
                    item.textEdit.range.end.character
                  ),
                  item.textEdit.newText
                );
              }
              return result;
            });
          } catch (_) {
            return [];
          }
        },
      },
      "."
    ),
    vscode.languages.registerHoverProvider(
      { language: "uray", scheme: "file" },
      {
        async provideHover(document, position) {
          try {
            if (!client) return null;
            const response = await client.request("textDocument/hover", {
              textDocument: { uri: document.uri.toString() },
              position: { line: position.line, character: position.character },
            });
            if (!response) return null;
            const contents = new vscode.MarkdownString(
              response.contents?.value || ""
            );
            const range = response.range
              ? new vscode.Range(
                response.range.start.line,
                response.range.start.character,
                response.range.end.line,
                response.range.end.character
              )
              : undefined;
            return new vscode.Hover(contents, range);
          } catch (_) {
            return null;
          }
        },
      }
    ),
    vscode.languages.registerDocumentFormattingEditProvider(
      { language: "uray", scheme: "file" },
      {
        async provideDocumentFormattingEdits(document) {
          try {
            if (!client) return [];
            const edits = await client.request("textDocument/formatting", {
              textDocument: { uri: document.uri.toString() },
              options: { tabSize: 4, insertSpaces: true },
            });
            return (edits || []).map((edit) => new vscode.TextEdit(
              new vscode.Range(
                edit.range.start.line,
                edit.range.start.character,
                edit.range.end.line,
                edit.range.end.character
              ),
              edit.newText
            ));
          } catch (_) {
            return [];
          }
        },
      }
    )
  );
}

let client;

async function activate(context) {
  const output = vscode.window.createOutputChannel("U-Ray Language Server");
  const diagnostics = vscode.languages.createDiagnosticCollection("uray");
  context.subscriptions.push(output, diagnostics);
  client = await startClient(context, diagnostics, output);
  registerLanguageProviders(context);
  context.subscriptions.push(
    vscode.commands.registerCommand("uray.restartLanguageServer", async () => {
      if (client) await client.stop();
      client = await startClient(context, diagnostics, output);
    })
  );
}

async function deactivate() {
  if (client) await client.stop();
}

module.exports = { activate, deactivate };
