# PolyStrata — Agent Instructions

Version 0.2.20, engine 0.1.66. PolyStrata runs large mixture-of-experts models on a normal PC: one NVIDIA or AMD graphics card plus system RAM, on Windows or Linux, and on Apple Silicon Macs. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup of Qwen3.8-Flash-Next, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy; existing executable defaults may differ, so inspect the plan and choose the family explicitly.

## Repository layout

- **`engine/`**: C++/CUDA/HIP/SYCL/Metal engines. `strata` is Strata's engine (for Qwen3.8-Flash-Next: `src/`, `include/`, `metal/`, `sycl/`); `strata-poly` (`src/poly/`) is PolyStrata's own engine (GLM 5.3 Flash, DeepSeek V4 Flash, LFM2.5, Flint, Qwen3.6, Clover, Ornith 1.5, Gemma 4, Tiel Coder, MiniCPM-V, Kolibri 1). See [docs/BACKENDS.md](docs/BACKENDS.md), [docs/GLM.md](docs/GLM.md), [docs/ORNITH.md](docs/ORNITH.md), [docs/DEEPSEEK.md](docs/DEEPSEEK.md).
- **`terminal/`**: Setup (`terminal/setup.py`, started by `START-HERE.bat` / `setup.sh` at root), Python server with OpenAI- and Anthropic-compatible API + web Monitor (`terminal/serve/`), `polystrata.py`, and Strata's Terminal (`strata.py`, `strata_cli/`, `strata_control/`).
- **`tools/check`**: Single command for fast checks — `python tools/check` runs 7 steps: cmake-cpu, py-tests, py-serve, py-tools, py-optional, snapshot, docs. No GPU or model needed. Use `--only <steps>` to run subsets. Backend/model tests are separate CI commands.
- **`tools/packaging/`**: Engine packages, Terminal archives, signing, update feed. See [tools/packaging/README.md](tools/packaging/README.md).

The Qwen engine, the server, the web page and the Terminal come from [Strata](https://github.com/Niko1221/Strata). PolyStrata has no chat app of its own: the recommended app is [Linger](https://github.com/simplexai-labs/linger).

## Installing PolyStrata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**: check the PC, pick the model by RAM, run setup non-interactively, start and verify the server, connect the user's apps. Setup is `START-HERE.bat` on Windows and `./setup.sh` on Linux/Mac, from a git clone or source zip of https://github.com/simplexai-labs/PolyStrata. Never expose the server beyond `127.0.0.1` without `--api-key`. As an alternative to shell commands, PolyStrata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools. Setup does not make an unsupported model or backend compatible.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The packages and the update feed: [tools/packaging/README.md](tools/packaging/README.md) and [tools/packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md); Mac (Metal): [docs/MAC.md](docs/MAC.md).
- **Tests**: Run with `python tools/check --only py-tests,py-serve,py-tools,snapshot`. Backend tests are separate CI commands. The test suite lives in `terminal/tests/` with a heavy-duty `conftest.py`:
  - **Network guard**: Every test gets a socket-level block — any connection to non-loopback hosts fails immediately. A test that needs real network sets `STRATA_TEST_ALLOW_NETWORK=1`. Do not try to add workarounds; fix the test by faking the connection.
  - **Process-global state reset**: Tests share a single process; `conftest.py` resets `setup.py` globals (`SHAPE_ENGINE`, `OLD_GPUS`, `GPU_PICK`) and `strata_control.netpolicy.HOSTS` per test. Do not assume test isolation from module imports.
  - **Config home isolation**: All config/data paths point to a temp directory. Never write to the real `%APPDATA%\PolyStrata\` or `$XDG_CONFIG_HOME/strata/` during testing.
  - **Snapshot tests** (`terminal/tests/snapshot`): Test the setup/launch entry-point config. Use `STRATA_SNAPSHOT_UPDATE=1` to regenerate golden files. Runs with `--dist worksteal` for parallelism.
  - **Optional tests** (`py-optional`): Need `torch`; skipped automatically if absent.
  - Run a single file: `cd terminal && python -m pytest tests/terminal/test_foo.py -v`
  - Run a single step: `python tools/check --only py-tests` (or `py-serve`, `py-tools`, etc.)

- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers with what they were measured on. Make no claim without a measurement.
- After merging from Strata, `python terminal/tools/polystrata_names.py` rewrites PolyStrata names; its first lines say what it leaves alone. Merging also drops the desktop app and web page's Chat files (`chats-ui.js`, `chatstore.js`, `history.js`, `preview.js`, `math.js`, `math-adapter.js`, `ime.js`, `web/vendor/`). Run `tools/check --only py-tools` — the `test_dropped_paths.py` check fails while one is still back.

## Windows CUDA Build & MSBuild Cleanup

- Always run command in a background shell
- Configure and build `strata-poly` for NVIDIA RTX 40-series (`sm_89`) with MSBuild node reuse disabled (`-- /nr:false`) so worker processes exit immediately after compiling:
  ```powershell
  cmake -S engine -B build-qwen4 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
  cmake --build build-qwen4 --config Release --target strata-poly -j 6 -- /nr:false
  ```
- If lingering `MSBuild.exe` or `VBCSCompiler.exe` worker processes remain in RAM after a build, clean them up with:
  ```powershell
  Get-Process -Name "MSBuild", "VBCSCompiler" -ErrorAction SilentlyContinue | Select-Object Id, ProcessName, @{Name="RAM_MB";Expression={[math]::Round($_.WorkingSet64/1MB,1)}}
  Stop-Process -Name "MSBuild", "VBCSCompiler" -Force -ErrorAction SilentlyContinue
  ```


## Contributing a change or report

The rules are in **[.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or pull request, and follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
- **No remote pushes:** Never push commits or branches to any remote. Abandon any automatic push or push-to-remote attempt the AI makes.
