# jupyter_ai_acp_client

[![Github Actions Status](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/workflows/Build/badge.svg)](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/actions/workflows/build.yml)

A proof-of-concept package providing a client implementation of the Agent Client
Protocol (ACP) in Jupyter AI v3, as well as helper classes for other developers
to use when custom AI personas wrapping ACP agents.

This package provides a default ACP client implementation as `JaiAcpClient`.
This client provides a `prompt_and_reply()` method which calls the ACP server
and streams the reply back to the chat. In addition, it provides file read, file
write, and terminal use capabilities.

Grouped ACP tool call rendering in chat is provided by the
`jupyter-chat-components` JupyterLab extension.

This package also provides a default `BaseAcpPersona` class which can be easily
extended to add ACP agents as AI personas in JupyterLab. This base class takes
an additional `executable` argument which starts the ACP agent server. This
package also provides a default ACP client implementation as `JaiAcpClient`.

- `BaseAcpPersona` automatically creates new subprocesses for the ACP agent and
  client when needed. These are stored as class attributes, so all instances of
  the same ACP persona share a common ACP agent subprocess.

- Since `BaseAcpPersona` inherits from `BasePersona`, subclasses can be provided
  simply as entry points to become available for use in Jupyter AI. (see
  [documentation](https://jupyter-ai.readthedocs.io/en/v3/developers/entry_points_api/personas_group.html))

- Personas based on ACP now just need to derive from `BaseAcpPersona` and define
  the persona name, the persona avatar, and the `executable` starting the ACP
  agent server.

For example, the `@Claude` persona is defined in `claude.py` using less than
20 lines of code:

```py
class ClaudeAcpPersona(BaseAcpPersona):
    def __init__(self, *args, **kwargs):
        executable = ["claude-agent-acp"]
        super().__init__(*args, executable=executable, **kwargs)

    @property
    def defaults(self) -> PersonaDefaults:
        avatar_path = str(
            os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "static", "claude.svg")
            )
        )

        return PersonaDefaults(
            name="Claude",
            description="Claude Code as an ACP agent persona.",
            avatar_path=avatar_path,
            system_prompt="unused",
        )
```

Currently, this package provides 9 personas:

- `@Claude`
  - requires `claude-agent-acp`, installed via `npm install -g @agentclientprotocol/claude-agent-acp`
  - optional env variable `CLAUDE_CODE_EXECUTABLE` points to your custom-installed Claude executable location. By default, claude-agent-acp uses Claude packaged in `@agentclientprotocol/claude-agent-acp`.
- `@Kilo`
  - requires `kilo` CLI (>= 7.0.0), installed via https://kilo.ai/docs/getting-started
- `@Kiro`
  - requires `kiro-cli` (>= 1.25.0, < 3), installed via https://kiro.dev
- `@Mistral-Vibe`
  - requires `vibe-acp`, installed via `uv tool install mistral-vibe` or `pip install mistral-vibe`
- `@OpenCode`
  - requires `opencode` CLI (>= 1.0.0, < 3), installed via `npm install -g opencode-ai` or from https://opencode.ai
- `@Codex`
  - requires `codex-acp`, installed via `npm install -g @agentclientprotocol/codex-acp`
- `@Copilot`
  - requires the `copilot` CLI with built-in ACP support, installed via `npm install -g @github/copilot`, `brew install copilot-cli`, or the [official install docs](https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/install-copilot-cli)
  - auth via `copilot login` or `COPILOT_GITHUB_TOKEN` / `GH_TOKEN` / `GITHUB_TOKEN`
- `@Goose`
  - requires `goose` CLI (>= 1.8.0, < 2), installed via https://github.com/block/goose
  - auth via `goose configure`
- `@Pi`
  - requires the `pi` CLI (>= 1.0.0) and its ACP adapter `pi-acp` (>= 0.0.29), installed via `npm install -g @earendil-works/pi-coding-agent pi-acp`
  - auth via `/login` in `pi`, or a provider API key such as `ANTHROPIC_API_KEY`
  - `pi-acp` does not pass MCP servers to Pi: run `pi mcp add jupyter -- jupyter-server-mcp-proxy` to give Pi the Jupyter notebook tools

## Install

To install the extension, execute:

```bash
pip install jupyter_ai_acp_client
```

This installs the required Python packages. The extension requires JupyterLab 4.
Each persona also needs its agent CLI: see the list of personas above.

## Uninstall

To remove the extension, execute:

```bash
pip uninstall jupyter_ai_acp_client
```

## Configuration

### Hide options from the chat input toolbar

ACP agents expose config options, such as the model, the mode, or the effort
level. The chat input toolbar shows a control for each one. To hide some of
these controls, set `hidden_config_options` in your Jupyter server
configuration, for example in `jupyter_server_config.py`:

```python
# Categories: hide the mode and the effort level for all ACP personas.
c.BaseAcpPersona.hidden_config_options = ["mode", "thought_level"]

# Option ID: also hide the "fast" option of Claude. extend() keeps the entries
# above, and an assignment replaces them.
c.ClaudeAcpPersona.hidden_config_options.extend(["fast"])
```

`BaseAcpPersona` applies to all ACP personas. To change one agent only, use its
persona class: `ClaudeAcpPersona`, `CodexAcpPersona`, `CopilotAcpPersona`,
`GooseAcpPersona`, `KiloAcpPersona`, `KiroAcpPersona`, `MistralVibeAcpPersona`,
`OpenCodeAcpPersona`, or `PiAcpPersona`. A custom persona that extends
`BaseAcpPersona` accepts the setting under its own class name.

Each entry is a category or an option ID:

- **Category**: ACP defines the categories, so they are the same for all
  agents. The supported categories are `model`, `mode`, `thought_level`, and
  `model_config`. A category hides every option in it. `mode` and `model` also
  hide the modes and models that an agent exposes without a config option, such
  as ACP session modes and the Kiro model list.
- **Option ID**: each agent chooses its own IDs, so an ID is specific to one
  agent. For example, Claude has `fast` and `effort`, and Mistral Vibe has
  `thinking`. An ID hides exactly one option. Because other agents use other
  IDs, set an ID on a persona class.

Some options have no category, or a category that is not in this list. For
example, old versions of Mistral Vibe use `thinking` as a category. You can hide
these options only by their ID.

#### Find the option IDs and categories of an agent

1. Start the server with `--debug`, for example `jupyter lab --debug`.
2. Start a chat with the persona.
3. In the server log, find the lines that contain
   `ACP config options of '<persona class>'`.

These lines show each option as `ID (category)`, for example
`thinking (thought_level)`. `(None)` marks an option that you can hide only by
its ID.

#### What hiding does and does not do

- Hiding does not set or lock the value. The agent keeps its current value and
  can still change it, for example when Claude Code enters plan mode.
- The server ignores a change to a hidden option that comes with a chat message,
  for example from a browser tab that was open before you hid the option.
- When a new session starts, the server does not re-apply a value that a user
  selected before you hid the option.
- Requests to the `/api/ai/message` endpoint do not use this setting.

This setting is not a security control. To limit what an agent can do, use the
settings of the agent, for example the
[Claude Code managed settings](https://code.claude.com/docs/en/managed-settings).

## Troubleshoot

If you are seeing the frontend extension, but it is not working, check
that the server extension is enabled:

```bash
jupyter server extension list
```

If the server extension is installed and enabled, but you are not seeing
the frontend extension, check the frontend extension is installed:

```bash
jupyter labextension list
```

## Contributing

### Shared development environment (recommended)

For local development, we recommend using the
[Jupyter AI developer repository](https://github.com/jupyter-ai-contrib/jupyter-ai-devrepo).
It provides a shared environment with editable installations of the Jupyter AI
subpackages, including this ACP client and the persona manager. This is
especially useful when changes span multiple packages or need to be tested
together.

Follow the devrepo's [Getting started instructions](https://github.com/jupyter-ai-contrib/jupyter-ai-devrepo#getting-started)
to install the prerequisites and initialize the environment. Once set up:

- Run `just start` from the devrepo to launch JupyterLab.
- From the `jupyter-ai-acp-client/` submodule, run `just build` after frontend changes.
- Restart the JupyterLab server after backend changes.
- From the same submodule, run `just lint` and `just pytest` before opening a PR.

See the devrepo's [development guide](https://github.com/jupyter-ai-contrib/jupyter-ai-devrepo#development-guide)
for more details about the shared workflow.

### Development install

To develop this package in isolation instead, follow the standalone steps below.

Note: You will need NodeJS to build the extension package.

The `jlpm` command is JupyterLab's pinned version of
[yarn](https://yarnpkg.com/) that is installed with JupyterLab. You may use
`yarn` or `npm` in lieu of `jlpm` below.

```bash
# Clone the repo to your local environment
# Change directory to the jupyter_ai_acp_client directory

# Set up a virtual environment and install package in development mode
python -m venv .venv
source .venv/bin/activate
pip install --editable ".[dev,test]"

# Link your development version of the extension with JupyterLab
jupyter-builder develop . --overwrite
# Server extension must be manually installed in develop mode
jupyter server extension enable jupyter_ai_acp_client

# Rebuild extension Typescript source after making changes
# IMPORTANT: Unlike the steps above which are performed only once, do this step
# every time you make a change.
jlpm build
```

You can watch the source directory and run JupyterLab at the same time in different terminals to watch for changes in the extension's source and automatically rebuild the extension.

```bash
# Watch the source directory in one terminal, automatically rebuilding when needed
jlpm watch
# Run JupyterLab in another terminal
jupyter lab
```

With the watch command running, every saved change will immediately be built locally and available in your running JupyterLab. Refresh JupyterLab to load the change in your browser (you may need to wait several seconds for the extension to be rebuilt).

By default, the `jlpm build` command generates the source maps for this extension to make it easier to debug using the browser dev tools. To also generate source maps for the JupyterLab core extensions, you can run the following command:

```bash
jupyter lab build --minimize=False
```

### Development uninstall

```bash
# Server extension must be manually disabled in develop mode
jupyter server extension disable jupyter_ai_acp_client
pip uninstall jupyter_ai_acp_client
```

In development mode, you will also need to remove the symlink created by `jupyter-builder develop`
command. To find its location, you can run `jupyter labextension list` to figure out where the `labextensions`
folder is located. Then you can remove the symlink named `@jupyter-ai/acp-client` within that folder.

### Testing the extension

#### Server tests

This extension is using [Pytest](https://docs.pytest.org/) for Python code testing.

Install test dependencies (needed only once):

```sh
pip install -e ".[dev,test]"
# Each time you install the Python package, you need to restore the front-end extension link
jupyter-builder develop . --overwrite
```

To execute them, run:

```sh
pytest -vv -r ap --cov jupyter_ai_acp_client
```

#### Frontend tests

This extension is using [Jest](https://jestjs.io/) for JavaScript code testing.

To execute them, execute:

```sh
jlpm
jlpm test
```

#### Integration tests

This extension uses [Playwright](https://playwright.dev/docs/intro) for the integration tests (aka user level tests).
More precisely, the JupyterLab helper [Galata](https://github.com/jupyterlab/jupyterlab/tree/master/galata) is used to handle testing the extension in JupyterLab.

More information are provided within the [ui-tests](./ui-tests/README.md) README.

## AI Coding Assistant Support

This project includes an `AGENTS.md` file with coding standards and best practices for JupyterLab extension development. The file follows the [AGENTS.md standard](https://agents.md) for cross-tool compatibility.

### Compatible AI Tools

`AGENTS.md` works with AI coding assistants that support the standard, including Cursor, GitHub Copilot, Windsurf, Aider, and others. For a current list of compatible tools, see [the AGENTS.md standard](https://agents.md).
This project also includes symlinks for tool-specific compatibility:

- `CLAUDE.md` → `AGENTS.md` (for Claude Code)

- `GEMINI.md` → `AGENTS.md` (for Gemini Code Assist)

Other conventions you might encounter:

- `.cursorrules` - Cursor's YAML/JSON format (Cursor also supports AGENTS.md natively)
- `CONVENTIONS.md` / `CONTRIBUTING.md` - For CodeConventions.ai and GitHub bots
- Project-specific rules in JetBrains AI Assistant settings

All tool-specific files should be symlinks to `AGENTS.md` as the single source of truth.

### What's Included

The `AGENTS.md` file provides guidance on:

- Code quality rules and file-scoped validation commands
- Naming conventions for packages, plugins, and files
- Coding standards (TypeScript, Python)
- Development workflow and debugging
- Backend-frontend integration patterns (`APIHandler`, `requestAPI()`, routing)
- Common pitfalls and how to avoid them

### Customization

You can edit `AGENTS.md` to add project-specific conventions or adjust guidelines to match your team's practices. The file uses plain Markdown with Do/Don't patterns and references to actual project files.

**Note**: `AGENTS.md` is living documentation. Update it when you change conventions, add dependencies, or discover new patterns. Include `AGENTS.md` updates in commits that modify workflows or coding standards.

### Packaging the extension

See [RELEASE](RELEASE.md)
