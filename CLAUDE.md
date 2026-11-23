# Claude Code instructions

## Claude Science outputs

- Claude Science artifacts live under `~/.claude-science/` (start Claude Code with `--add-dir ~/.claude-science` to read them).
- Copy only. Never move, rename, edit or delete anything under `~/.claude-science/`: it breaks artifact links and version history there.
- Copy each result into `results/<YYYY-MM-DD>_<short-name>/`.
    - Include the reproducible script if the user downloaded it (artifact menu > Provenance > Code).
    - Check that the script runs with `.venv/bin/python` from the repository root, then fix paths if needed.
- Change requests from Claude Science are `docs/requests/request_<topic>.md`: apply the **Change**, run the **Check**, and report the outcome.
    - After applying one, move it to `docs/requests/done/` (create the folder if missing).
- Claude Science edits small Markdown changes directly; review them with `git diff` before committing.

## Conventions

- Python through the project environment only: `.venv/bin/python`, `.venv/bin/pip install -r requirements.txt`.
- Add a package by adding it to `requirements.txt` first, then installing from the file.
- `datasets/scripts/requirements.txt` is only for rebuilding the datasets. Keep it separate.
- Never commit dataset tables or `datasets/lqo_data/`.
