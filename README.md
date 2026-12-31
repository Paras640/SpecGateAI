# SpecGate AI


**SpecGate AI** helps you make sense of everyday documents—such as invoices and agreements—by checking details quietly in the background before giving you a clear, grounded answer.

Instead of relying on guesswork, it keeps your files local and highlights what it actually read so you stay in control.



## Status

Currently in active development.

## Setup

Use the same Python version across the team (**Python 3.12** recommended).

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your local values (never commit `.env`, `client_secret*.json`, or `token*.json`):
   ```powershell
   Copy-Item .env.example .env
   ```

4. **Hugging Face authentication (for private model repos):**
   ```powershell
   hf auth login
   ```
   Or via Python:
   ```powershell
   python -c "from huggingface_hub import login; login()"
   ```

5. **Run tests:**
   ```powershell
   pytest -v
   ```

6. **Quick import check (after full dependencies are installed):**
   ```powershell
   python -c "import fastapi, langgraph, z3, pydantic, pypdf, faiss, huggingface_hub; print('ALL GOOD')"
   ```

## Repository Layout

| Folder | Area |
| --- | --- |
| `ai/` | Models, prompts, and fine-tuning |
| `backend/` | API, strict rule schema, GST rates, and Z3 compiler |
| `tools/` | RAG, OCR, web search, and MCP tools |
| `ui/` | Frontend screen and model list |
| `deploy/` | Deployment and proxy configuration |
| `tests/` | Automated unit and regression tests |

## Disclaimer

SpecGate AI is an informational verification tool and does not provide legal, tax, or financial advice.
