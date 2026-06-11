# RAG Chunking Lab

## How To Run

1. Open the workspace in VS Code:
   ```bash
   code "RAG_chunking .code-workspace"
   ```
2. Open `chunking_strategies.ipynb`, or run the helper script directly:
   ```bash
   python3 process_assets.py
   ```
3. If you want an isolated Python environment, activate `.venv` first or select it as the notebook kernel.
4. Install the pinned notebook dependencies if needed:
   ```bash
   python3 -m pip install -r requirements-py314.txt
   ```
5. Add `OPENAI_API_KEY` to your environment or `.env` before running the transcription step.
6. Run the notebook cells from top to bottom, or execute `process_assets.py` to write the transcript and load the PDF in one step.

## Repository Map

- `chunking_strategies.ipynb` - Main notebook for the chunking experiment.
- `requirements-py314.txt` - Pinned Python 3.14 dependency set for the notebook.
- `process_assets.py` - Shared helper script for loading the audio, transcribing it, and loading PDFs.
- `lab_summary.md` - Short narrative summary for the lab.
- `RAG_chunking .code-workspace` - VS Code workspace file for opening this folder.
- `The_Blueprint_For_Trustworthy_AI.m4a` - Audio reference asset.
- `ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf` - English PDF reference.
- `ethics_guidelines_for_trustworthy_ai-fr_87FE7A3C-D03D-9305-81A653DDA84B5A60_60427.pdf` - French PDF reference.
- `.env` - Local environment variables placeholder.
- `.gitignore` - Git ignore rules placeholder.
- `downloads/` - Saved PDF downloads when the PDF source is a URL.
- `transcripts/` - Output folder for saved transcripts.
- `.venv/` - Local Python virtual environment.

## Notes

- Keep any required narrative paragraph in `lab_summary.md`, not in this README.
- Add notebook outputs, code, or supporting assets as the lab evolves.
