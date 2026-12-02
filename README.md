# UPSC Smart Notes
Local AI notebook: newspaper text / image / PDF -> structured UPSC notes. FastAPI + SQLite + Ollama + Tesseract. No paid APIs.

## Run from GitHub (Codespaces, no install)
1. Push this repo to your GitHub account (private recommended - the app has no login).
2. Get a free Gemini key at https://aistudio.google.com/apikey
3. Repo -> Settings -> Secrets and variables -> Codespaces -> New secret: `GEMINI_API_KEY`.
4. Click **Code -> Codespaces -> Create codespace on main**. It installs everything and starts the app;
   open the forwarded port 8000 (keep it Private). Notes are stored inside the codespace; deleting it deletes them.
Free Codespaces hours are limited and the codespace stops when idle.

## Run locally with Ollama
### 1. Install prerequisites
- Python 3.10+
- Ollama: https://ollama.com/download, then `ollama pull llama3.1:8b` (use `llama3.2:3b` on low-RAM PCs)
- Tesseract OCR: Windows - installer from https://github.com/UB-Mannheim/tesseract/wiki (add to PATH);
  Ubuntu - `sudo apt install tesseract-ocr`; macOS - `brew install tesseract`

## 2. Setup
```
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env       # Linux/macOS: cp .env.example .env
```
## 3. Run
```
ollama serve                 # skip if Ollama already runs in background
uvicorn app.main:app --reload
```
Open http://localhost:8000. Check **Settings** to see if Ollama and Tesseract are detected.
The database (`data/notes.db`) is created automatically.

## Using it
Newspaper Notes (paste) or Upload (image/PDF -> verify OCR text) -> Generate -> edit -> Save.
Saved notes auto-save when edited. Revision uses spaced repetition (1, 3, 7, 16, 35 days).

## Notes
- Image text is read with Tesseract OCR and then structured by the text model. A vision model is not used.
- Duplicates (same headline + date) are rejected.
- Quality of notes depends on the Ollama model; bigger models give better notes. Always verify facts.
