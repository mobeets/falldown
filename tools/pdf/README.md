# PDF queue: naming and processing

Every paper in this repo is stored under one name, used identically for the
queued PDF, the converted Markdown, and the archived PDF. The converter keeps
the queue filename, so the name must be set **before** queueing.

## Naming convention

```
<Authors> <Year> <Title>.pdf
```

| part | rule |
|---|---|
| **Authors** | first author's surname; `et al` for three or more authors; `and` for two (`Bishop and Gagne`); surname alone for one (`Daw`) |
| **Year** | four digits, publication year (not preprint posting date if the version of record differs) |
| **Title** | title as published, original capitalisation, punctuation that is illegal in a filename removed |

Examples already in the corpus:

```
Daw 2009 Trial-by-trial data analysis using computational models
Bishop and Gagne 2018 Anxiety Depression and Decision Making A Computational Perspective
Courellis et al 2024 Abstract representations emerge in human hippocampal neurons during inference
Mattar and Lengyel 2022 Planning in the brain
Ji-An et al 2025 Discovering Cognitive Strategies With Tiny Recurrent Neural Networks
```

### Title normalisation

- A colon separating title and subtitle becomes ` - `
  (`Decoding the brain - From neural representations to mechanistic models`).
- Remove `?`, `!`, `,`, `.`, `;`, `(`, `)`, `'`, `"`, `/`, `\`, `|`, `*`, `<`, `>`.
- Keep hyphens inside words (`Ji-An`, `Resource-rational`).
- Collapse repeated spaces; no trailing period.

Legacy files that predate this rule are left as they are (`Huys et al 2012`
drops the colon without a dash; `Perkel Gerstein and Moore 1967` spells out all
three authors). Do not rename existing papers just to conform.

## Adding a paper

1. Find the PDF in Zotero: `~/Zotero/storage/<KEY>/<file>.pdf`. The authoritative
   metadata is in `~/Zotero/zotero.sqlite` (items → creators, date, attachment).
2. Copy it into `papers/queue/` under the convention above.
3. Run the converter with the interpreter that has `marker-pdf`:

   ```bash
   .venv-marker/bin/python tools/pdf/preprocess_math_pdfs.py
   ```

   (Windows path in the script docstring: `Python311\python.exe`.)

   On Linux, marker's equation recogniser needs a local `llama-server`
   (`llama.cpp`). Install a CPU build and put it on `PATH`, or set
   `LLAMA_CPP_BINARY=/path/to/llama-server`. Without it, conversion fails with
   `SpawnError: llama-server binary not found`.
4. Check `papers/md/<same name>.md`: >1000 words and `$...$` / `$$...$$` intact.
   The source PDF is moved to `papers/archive/` automatically.
5. Ingest into the root graph (`graphify-out/` at the repo root), not into
   `papers/md/`:

   ```bash
   graphify extract . --backend gemini --max-concurrency 1
   ```

If marker returns a near-empty `.md`, fall back to PyMuPDF text extraction
(lossy, no LaTeX) and re-ingest — see `.claude/skills/pdf-preprocess`.
