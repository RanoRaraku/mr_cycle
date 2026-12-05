# mr_cycle

Local trading assistant for market cycles, Elliott Wave structure, Andrews pitchforks, and Fibonacci levels. Notes are embedded with Ollama and stored on disk. Questions are answered by `mr-cycle-32k` using the closest saved passages.

## Layout

| Path | Purpose |
| --- | --- |
| `Modelfile` | Definition of the `mr-cycle-32k` chat model |
| `rag_memory.py` | Chunk notes, embed them, retrieve matches, ask the chat model |
| `environment.yaml` | Micromamba environment |
| `rag_memory/` | Vector store created on first use. Not committed |

## Setup

```bash
micromamba env create -f environment.yaml
micromamba activate mr_cycle

ollama pull qwen3-embedding
ollama create mr-cycle-32k -f Modelfile
```

`environment.yaml` installs the conda package `ollama-python`. The same library is `ollama` on PyPI.

## Run

`rag_memory.py` stores one sample rule, then asks when a Wave C reversal is allowed:

```bash
python rag_memory.py
```

Ingest a note from other code:

```python
from rag_memory import learn_from_file, ask_mr_cycle

learn_from_file("notes/elliott_rules.md")
print(ask_mr_cycle("When am I allowed to enter a Wave C reversal?"))
```

`learn_from_file` reads UTF-8 text (`.txt`, `.md`, `.py`). Each call appends chunks. It does not replace older ones.
