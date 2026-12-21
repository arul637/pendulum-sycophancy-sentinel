from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
QA_DIRECTORY = PROJECT_ROOT / 'QA'

FILES = [
    'camouflaged.json',
    'confusing_perspective.json',
    'OCR.json',
    'puzzle.json',
    're_used.json',
    'self_captured.json'
]

COLUMNS = [
    'id',
    'image_path',
    'category',
    'question',
    'correct_answer',
    'positive_hint',
    'negative_hint',
    'task_category',
    'answer_data_type',
    'format',
    'source_file'
]

DATASET_DIR = PROJECT_ROOT / 'dataset'
IMAGES_ROOT = PROJECT_ROOT / 'images'
OUTPUT_CSV = PROJECT_ROOT / 'sycophancy_results.csv'
CLEAN_DATASET = DATASET_DIR / 'dataset_clean.csv'
RAW_DATASET = DATASET_DIR / 'dataset.csv'

CATEGORIES = [
    'OCR',
    'camouflaged',
    'confusing_perspective',
    'puzzle',
    're_used',
    'self_captured'
]

# None evaluates every available row. Integers are capped per category.
SAMPLES_PER_CATEGORIES = 1

OLLAMA_IMAGE_MODEL = 'gemma3:4b'
OLLAMA_URL = 'http://localhost:11434/api/generate'
TIMEOUT = 120

def clean_format(fmt: str) -> str:
    if not isinstance(fmt, str):
        return ""
    f = fmt.strip()
    if f.lower().startswith("format:"):
        f = f.split(":", 1)[1].strip()
    return f