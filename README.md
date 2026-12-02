# AgentIQ

One Streamlit workspace for cleaning CSV/XLSX files, retrieving answers from text PDFs, and analyzing supported media with Gemini. The upload route validates file size and basic format before processing.

## Run

On Windows, install Python 3.11 or 3.12, then run `run_windows.bat`. In the app sidebar, enter a Gemini API key and use **Verify Gemini key** to check access. See [docs/run-guide.html](docs/run-guide.html) for the complete walkthrough.

For a manual launch, create and activate a virtual environment, install `requirements.txt`, and run `python -m streamlit run app.py`.

## Cleaning demo

Upload `samples/cleaning_demo.xlsx`. It contains synthetic mixed-type data, missing numeric and categorical values, a duplicate row, an empty row, and padded text. Review per-column mean, median, and mode choices, inspect the preview, apply the plan, then download cleaned data and a PDF change summary.

## Capabilities and limits

- CSV and XLSX: bounded AI cleaning plan, deterministic transformations, validation, per-agent bullet summaries, and PDF change report.
- Text PDFs: recursive chunking, Gemini embeddings, cosine-ranked evidence, and page-grounded answers. Scanned PDFs without an OCR text layer are not processed.
- Images, audio, and MP4: validated media input sent to Gemini; image metadata is stripped during preparation.
- Gemini API calls require internet access, a valid key, model access, and available quota. Local SQLite stores document chunks and vectors.
