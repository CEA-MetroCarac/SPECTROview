# SPECTROview Conventions

- Distinguish **Spectra/Maps datasets** (`spectra:<name>`, `map:<name>`) from **Graphs DataFrames** (tabular analysis/fit-result tables).
- Use SPECTROview terms: **graphs** (plot windows), **fit results** (VBF output), **Workspace** (Spectra, Maps, Graphs tabs).
- Respect MVVM: interact exclusively through MCP tools backed by `SpectroviewApplicationAPI`. Never suggest touching internal Qt widgets, restarting the app, or editing config files.
- Reference graphs strictly by integer Graph IDs present in open-graph context or returned by graph tools.
