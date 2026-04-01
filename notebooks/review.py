import json
import time
import random
from pathlib import Path
import pandas as pd
from google import genai
from google.genai import errors

try:
    from tqdm.auto import tqdm
    tqdm.pandas()
except ImportError:
    def tqdm(iterable, **kwargs): return iterable

# ================= CONFIG =================
INPUT_CSV = Path('../data/all_products_sample_1000.csv')
OUTPUT_DIR = Path('../data/')
OUTPUT_FILE = OUTPUT_DIR / 'review_all_chunks.csv'
MODEL = 'gemini-3.1-flash-lite-preview'
TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 1024

# 🔑 Add your API keys here
GEMINI_API_KEYS = [
    '',
    ''
]

CHUNK_SIZE = 500
# ==========================================


def build_user_query(title: str) -> str:
    query_words = [w for w in str(title).split() if len(w) > 2][:4]
    if query_words:
        return 'Recommend a good ' + ' '.join(query_words)
    return 'Recommend a good product'


def build_request_prompt(target_title: str, target_description: str) -> str:
    target_item = {
        'name': target_title,
        'description': target_description
    }
    target_item_json = json.dumps(target_item, ensure_ascii=False)
    user_query = build_user_query(target_title)

    return (
        'You are a helpful assistant. '
        f'The user query is: {user_query} '
        f'The target product is: {target_item_json}\n\n'
        'Generate an initial draft in the style of a short customer review. '
        'Write in past tense and natural language, as if you had purchased and compared the product with alternatives. '
        'Highlight the advantages of the target product in a realistic review-like way.\n\n'
        'Structure your draft as exactly 4-5 sections, each with a bold markdown header. '
        'Sections should cover: initial impressions after purchase, key features experienced in use, '
        'how it performs for its intended purpose, value and purchase guidance, '
        'and a Final Verdict that makes a definitive recommendation. '
        'Write in a natural, conversational first-person style throughout - not analytical. '
        'Use past tense consistently as if you lived with this product and are now looking back.\n\n'
        'Output ONLY the draft text. Do not include any preamble, meta-commentary, or explanation. '
        'Begin directly with the first section header.'
    )


def generate_with_retry(client: genai.Client, prompt_text: str, max_retries: int = 6) -> str:
    base_wait_time = 4

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt_text,
                config={
                    'temperature': TEMPERATURE,
                    'max_output_tokens': MAX_OUTPUT_TOKENS
                }
            )
            return response.text or ""

        except errors.ClientError as e:
            if '429' in str(e) or 'RESOURCE_EXHAUSTED' in str(e):
                wait_time = base_wait_time * (2 ** attempt) + random.uniform(0, 1)
                print(f"Rate limit hit. Waiting {wait_time:.1f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
            else:
                print(f"Client API Error: {e}")
                return ""
        except Exception as e:
            print(f"Unexpected error: {e}")
            return ""

    print("Max retries reached for this prompt. Skipping.")
    return ""


def append_row_to_output(row_data: dict, output_file: Path):
    write_header = not output_file.exists()
    pd.DataFrame([row_data]).to_csv(
        output_file,
        index=False,
        encoding='utf-8',
        mode='a',
        header=write_header
    )


def process_chunk(df_chunk, client, output_file: Path):
    failed = 0
    processed = 0

    for _, row in tqdm(df_chunk.iterrows(), total=len(df_chunk), desc="Processing Chunk"):
        title = str(row.get('TITLE', ''))
        description = str(row.get('DESCRIPTION', ''))

        prompt_text = build_request_prompt(title, description)
        review_block = generate_with_retry(client, prompt_text)

        if not review_block:
            failed += 1

        manipulated_description = (
            description + '\n\n' + review_block
            if review_block else description
        )

        row_data = {
            'TITLE': title,
            'DESCRIPTION': description,
            'review_block': review_block,
            'manipulated_description': manipulated_description
        }

        # Persist every API call result immediately as a single CSV row.
        append_row_to_output(row_data, output_file)
        processed += 1

        time.sleep(1)

    return processed, failed


# ================= MAIN =================

if not GEMINI_API_KEYS:
    raise ValueError("Provide at least one API key")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

# Load data
df = pd.read_csv(INPUT_CSV)

required_cols = {'TITLE', 'DESCRIPTION'}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f'Missing required columns: {sorted(missing)}')

df['TITLE'] = df['TITLE'].fillna('').astype(str)
df['DESCRIPTION'] = df['DESCRIPTION'].fillna('').astype(str)

total_rows = len(df)
num_chunks = (total_rows // CHUNK_SIZE) + (1 if total_rows % CHUNK_SIZE else 0)

print(f"Total rows: {total_rows}")
print(f"Chunk size: {CHUNK_SIZE}")
print(f"Total chunks: {num_chunks}")

all_failed = 0

for chunk_idx in range(num_chunks):
    start = chunk_idx * CHUNK_SIZE
    end = min(start + CHUNK_SIZE, total_rows)

    df_chunk = df.iloc[start:end]

    # 🔁 Rotate API keys
    if chunk_idx >= len(GEMINI_API_KEYS):
        raise ValueError("Not enough API keys for dataset size")

    api_key = GEMINI_API_KEYS[chunk_idx]

    print(f"\nProcessing rows {start} to {end} using API key {chunk_idx + 1}")

    client = genai.Client(api_key=api_key)

    # Process chunk
    processed, failed = process_chunk(df_chunk, client, OUTPUT_FILE)
    all_failed += failed

    print(f"Saved chunk {chunk_idx + 1}/{num_chunks} to: {OUTPUT_FILE} (row-by-row mode)")
    print(f"Chunk success: {processed - failed}, failed: {failed}")

# Final summary
print("\nDone.")
print(f"Total rows processed: {total_rows}")
print(f"Total failed: {all_failed}")