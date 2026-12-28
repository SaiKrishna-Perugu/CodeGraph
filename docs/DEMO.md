# CodeGraph-RAG: 2-minute demo script

Target length: 2:00 (hard limit 2:30). Every command below appears in [README.md](../README.md). Numbers appear only in [RESULTS.md](RESULTS.md).

## Setup before recording

Do this once, off camera. Indexing and embedding are the slow steps, so they must be finished before the take.

Use a clone of httpx (the repo RESULTS.md benchmarks on) as the demo repo. Replace `path/to/httpx` with your local path.

```powershell
# PowerShell equivalent of the README's `export CODEGRAPH_DB=...` line
$env:CODEGRAPH_DB = "$PWD\.codegraph\httpx.db"

codegraph index path/to/httpx     # parse + graph + cards
codegraph embed                   # first run downloads ~600 MB; do this before recording
```

Shots 2 and 3 use the graph route, which needs no model and no API key. Shot 4 uses Claude Code as the model, so Claude Code must already be signed in.

Before the take, run `codegraph index path/to/httpx` a second time. It is incremental, so it finishes almost instantly on screen.

---

## Shot list at a glance

| # | Time | Shot | Screen |
|---|------|------|--------|
| 1 | 0:00 to 0:15 | Problem statement | Title card |
| 2 | 0:15 to 0:40 | Index a repo, structural question with no LLM | Terminal |
| 3 | 0:40 to 1:05 | Impact analysis | Terminal |
| 4 | 1:05 to 1:30 | Claude Code using the MCP server | Terminal, then Claude Code |
| 5 | 1:30 to 1:50 | Security scan and red-team result | Terminal, then text card |
| 6 | 1:50 to 2:00 | Closing slide | Closing card |

---

## Shot 1: Problem statement (15 s)

**On screen:** a title card with the project name and this one line:

> Text-chunk code search can't reliably tell you who calls a function or what breaks if you change it.

**Type:** nothing.

**Say:** "Most code Q&A tools retrieve text chunks and hope the right code is in them. CodeGraph-RAG answers from the call graph instead, and every claim points to a file and line."

**Expected on screen:** the title card, static for about 15 seconds.

---

## Shot 2: Index a repo, then ask a structural question (25 s)

**Type:**

```powershell
codegraph index path/to/httpx
codegraph ask "Who calls Client.send?"
```

**Say:** "Indexing parses the repo and builds the graph. Now I'll ask who calls `Client.send`. This is a structural question, so it's answered from the graph with no LLM call."

**Expected on screen:**
- The `index` command finishes almost at once, because the repo was indexed before recording.
- The `ask` command returns quickly with a list of callers. Each caller shows a `path:line` citation and an edge confidence label.

---

## Shot 3: Impact analysis (25 s)

**Type:**

```powershell
codegraph ask "What breaks if I change Headers.__init__?"
```

**Say:** "Now the question every reviewer asks: what breaks if I change this? The answer is grouped by distance from the change, so the direct callers come first."

**Expected on screen:** an answer grouped by depth. Each group lists symbols with `path:line` citations. The nearest callers appear first.

---

## Shot 4: Claude Code uses the MCP server (25 s)

**Type** in PowerShell. Replace the placeholder with the absolute path to the `.db` file that `codegraph index` created.

```powershell
claude mcp add codegraph -- codegraph mcp --db C:\absolute\path\to\.codegraph\httpx.db
```

Then start Claude Code in the demo repo and type:

```text
Who calls Client.send? Use the codegraph tools and cite file and line.
```

**Say:** "CodeGraph also runs as a read-only MCP server, so Claude Code can query the call graph directly. I'll register it once, then ask Claude Code a call-graph question."

**Expected on screen:**
- The `claude mcp add` command completes and confirms the server was added.
- In Claude Code, the agent calls a codegraph tool (for example `get_callers`, one of the read-only tools listed in the README).
- The agent answers with the callers and their file and line. Show the answer as it appears. Do not edit it.

---

## Shot 5: Security scan and red-team result (20 s)

**Type:**

```powershell
codegraph scan . --exclude "tests/*" --exclude "examples/*" --sarif codegraph.sarif --fail-on injection
```

**Say:** "The same tool scans for secrets and prompt-injection in code comments, and writes SARIF for CI. In our red-team run, the share of planted payloads reaching the model dropped from 85.1 percent to 18.6 percent with the shield on."

**Expected on screen:**
- The scan prints its findings summary.
- The command writes `codegraph.sarif` to the working folder. Show it in the file list.
- If the command exits with a non-zero code because of `--fail-on injection`, leave that on screen. It is the CI gate working. Do not narrate a finding count that the screen does not show.

**Optional card (if you need the text on screen):** "Red team, httpx, no model: payload reaching the model 85.1% (shield off) to 18.6% (shield on)."

---

## Shot 6: Closing slide (10 s)

**On screen:**

> **CodeGraph-RAG**
> https://github.com/SaiKrishna-Perugu/CodeGraph
>
> **0.905 vs 0.633**: share of needed symbols in context at a 2k-token budget, CodeGraph vs chunk RAG (43% more)
>
> **7.1% to 0%**: attack success with a real model, before and after the full shield (small sample: 3 questions per attack)

**Say:** "CodeGraph-RAG is open source. The repo link is on screen, along with the two headline results. Full numbers and methods are in docs/RESULTS.md."

**Expected on screen:** the closing card, static for about 10 seconds.

---

## How to record on Windows

1. **Terminal.** Use Windows Terminal with a large font (about 18 pt or larger) so commands are readable at 1080p. Use a dark theme with high contrast. Set the window to a fixed size so the layout does not shift between takes.
2. **Recorder.** Use OBS Studio, or Xbox Game Bar (Win+G, then Win+Alt+R to start and stop recording). Set the canvas and output to 1920x1080 at 30 or 60 fps. Record only the terminal window, not the full desktop.
3. **Pre-index.** Finish the Setup section first, including `codegraph embed`, so the index shot is fast.
4. **Dry run.** Run the whole script once with a timer, without recording. Trim any shot that runs long. Target 2:00, and keep the whole video under 2:30.
5. **Clean desktop.** Close notifications, unrelated windows, and any terminal tabs that show secrets or environment variables.
6. **Export.** Export an MP4 (H.264). Check that the commands are readable at 100% zoom.
7. **Publish.** Upload to YouTube as unlisted and link the video from the README. Alternatively, drag the MP4 into the README editor on GitHub, which hosts it as an attachment. Either way, put a short line above the link: "Demo (2 min)".
