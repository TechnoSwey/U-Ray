# U-Ray language support for VS Code

This local extension adds `.ur` language detection, TextMate syntax
highlighting, `//` comments, bracket matching, automatic closing pairs, and a
dependency-free Language Server Protocol client. The language server provides
syntax/static-shape diagnostics, completions, hover documentation, and document
formatting.

The server runs locally through Python and analyzes the open document in the
U-Ray repository. It does not send source code anywhere. Python 3 is required.
The extension is not published to the Visual Studio Marketplace.

## Install locally

From the U-Ray repository root on Linux or macOS:

```bash
mkdir -p ~/.vscode/extensions/technoswey.uray-language-0.1.0
cp -R vscode/uray-language/. \
  ~/.vscode/extensions/technoswey.uray-language-0.1.0/
```

Restart VS Code or run **Developer: Reload Window**. Files ending in `.ur`
will use U-Ray highlighting and language features automatically when the U-Ray
repository is open as a workspace. On Windows, copy the extension folder into
`%USERPROFILE%\.vscode\extensions\technoswey.uray-language-0.1.0`.

If the repository is not a workspace folder, set
`uray.languageServer.repositoryPath` to its absolute path. Set
`uray.languageServer.python` if your Python executable is not named `python3`.
Use **U-Ray: Restart Language Server** after changing these settings.

No npm packages or external language-server dependencies are required.
