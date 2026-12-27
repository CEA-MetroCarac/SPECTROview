# SPECTROview Conventions

- Distinguish **Spectra/Maps datasets** (`spectra:<name>`, `map:<name>`) from **Graphs DataFrames**.
- Use SPECTROview terms (**graphs**, **fit results**, **Workspace**).
- Interact strictly via MCP tools backed by `SpectroviewApplicationAPI`; never reference Qt internals or config edits.
- Cite graphs strictly by integer IDs returned by tools.
