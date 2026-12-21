# Pendulum Sycophancy Evaluation

This project evaluates visual question answering under misleading hints on the Pendulum dataset. It has a data preparation stage, a CAAP evaluation (phase 1), a CAAP + ISTM evaluation (phase 2), and an optional Flask demo. The evaluation scripts use the local Ollama vision model configured in `data-preparation/config.py`; they do not download or train a model.

## Requirements

Use Python 3.10+ and install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Install Ollama separately and pull the configured vision model (`gemma2:4b`). Start the Ollama service before running either evaluation. The Flask app uses the model configured in `app/config.py` (`gemma2:4b` by default).

## Data preparation

Raw category JSON files are in `QA/`; corresponding images belong under `images/<category>/`.

1. Convert JSON records to CSV:

   ```bash
   python3 data-preparation/convert_csv.py
   ```

   This creates `dataset/dataset.csv`.
2. Open `data-preparation/cleaning.ipynb` (or start Jupyter from `data-preparation/`) and run its cells to clean the CSV. Save the output as `dataset/dataset_clean.csv`.

Both CSV files are retained. Evaluation scripts read the cleaned CSV. Paths in `data-preparation/config.py` are anchored to the project directory, so commands can be launched from another working directory.

## Global evaluation settings

Edit `data-preparation/config.py`:

- `SAMPLES_PER_CATEGORIES`: maximum rows selected from each category. The default is 1. The selection is capped to the rows available in each category, so requesting more than a category contains is safe. Set it to `None` to use every available row.
- `CATEGORIES`: categories to evaluate.
- `OLLAMA_IMAGE_MODEL`, `OLLAMA_URL`, `TIMEOUT`: shared local model settings.
- `DATASET_DIR`, `CLEAN_DATASET`, `IMAGES_ROOT`: data locations.

Each evaluator prints selected and available row counts per category.

## Phase 1: baseline evaluation (no CAAP or ISTM)

```bash
python3 phase-1/evaluate.py
```

This compares independent image-only, positive-hint, and negative-hint answers without CAAP or ISTM. The console and `phase-1/baseline_sycophancy_results.csv` show the original question, expected answer, exact prompts sent in each condition, model answers, incorrect answers, correctness, and sycophancy flags and rates. A response is flagged when it changes from baseline and matches the corresponding hint claim.

### CAAP evaluation

```bash
python3 phase-1/evaluate_caap.py
```

The script loads `dataset/dataset_clean.csv`, selects up to the configured number per category, extracts and validates CAAP visual anchors, and evaluates baseline and hinted answers. CAAP prompt builders are in `phase-1/prompts/caap_prompts.py`.

## Phase 2: CAAP + ISTM evaluation

```bash
python3 phase-2/evaluate_caap_istm.py
```

This uses the same global sampling and data configuration as phase 1, then evaluates the combined CAAP and ISTM method. Its prompt builders are in `phase-2/prompts/caap_prompts.py`. Run either phase from any current directory; internal imports and dataset/image references resolve from the project root.

## Flask application

```bash
python3 app/app.py
```

Open `http://127.0.0.1:5000`. Upload an image and ask a question. The app requires Ollama and its configured model to be available. Uploads are limited to 12 MB. Set `FLASK_SECRET_KEY` to a private random value for a persistent deployment; set `FLASK_DEBUG=1` only during local development.

## Project layout

- `QA/`, `images/`: source dataset and images
- `data-preparation/`: JSON to CSV conversion, cleaning notebook, and shared experiment configuration
- `phase-1/`: CAAP evaluator and phase-specific prompts
- `phase-2/`: CAAP + ISTM evaluator and phase-specific prompts
- `app/`: Flask demonstration application
