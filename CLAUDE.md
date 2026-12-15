# Telecom-Digital-Twin Codebase Navigation Rules

This workspace contains the Vienna Operator A Digital Network Twin codebase (`src/`, `web/`, `tests/`, `config/`, `docs/`, `materials/`), a compact master map in `INDEX.md`, and a Graphify knowledge graph in `graphify-out/graph.json` (served via the `graphify-code` MCP server).

## Smart Lookup Routing (Minimize Tokens & Latency)
Choose the cheapest accurate path based on the question type:

1. **Always start with `INDEX.md` (~2K tokens)** to identify which module(s), tests, frontend handlers, or plan sections are relevant and get **exact symbol/section line numbers** before reading any source file.
2. **Architectural, dependency, impact, or cross-layer questions** (e.g., *"what calls `load_config()`?"*, *"what breaks if `WhatIfEngine` changes?"*, *"how do docs/plans map to code?"*, *"communities & bridge nodes"*):
   - Use `graphify-code` MCP tools (`query_graph`, `get_neighbors`, `affected`, `shortest_path`, `get_community`, `god_nodes`, `graph_stats`) or `graphify-out/GRAPH_REPORT.md`.
   - For terse `file:line` lookups from the shell, you can also run `/home/ahmad/miniforge3/envs/colab/bin/graphify` (`def`, `callers`, `callees`, `chain`, `importers`, `tests`, `outline`).
   - Answer directly from the graph when exact implementation lines are not required.
3. **Exact implementation edits, debugging, or line-level inspection**:
   - Jump straight from `INDEX.md` (or `graphify-code` / `rg -n`) to targeted `read_file(StartLine, EndLine)` calls.
   - **Never guess line ranges** when opening large files like `src/app.py` (1,530 lines) or `web/app.js` (2,969 lines) — use exact line numbers from `INDEX.md` or `rg -n`.
4. **Research papers & theoretical references**:
   - Query the companion `graphify-papers` MCP server or `/home/ahmad/Projects/Gp/Papers/INDEX.md` when linking code/plans to Sionna RT, oneTwin, AWDT, or Bayesian optimization literature.

## Updating the Graph
When code, configs, docs, or plans change:
1. Run `/graphify --update` (or `cd /home/ahmad/Projects/Gp/code/Telecom-Digital-Twin && /home/ahmad/miniforge3/envs/colab/bin/graphify update`).
2. Update `INDEX.md` if new modules, key symbols, or plan documents are added.
