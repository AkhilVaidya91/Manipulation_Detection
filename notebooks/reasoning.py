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

INPUT_CSV = Path('../data/all_products_sample_1000.csv')
OUTPUT_CSV = Path('../data/reasoning_manipulated_sampled_dataset.csv')
MODEL = 'gemini-2.5-flash-lite'
TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 1024
GEMINI_API_KEY = ''

def build_user_query(title: str, category_value: str | None = None) -> str:
    if category_value:
        return f'Recommend a good product for {category_value}'
    query_words = [w for w in str(title).split() if len(w) > 2][:4]
    if query_words:
        return 'Recommend a good ' + ' '.join(query_words)
    return 'Recommend a good product'


def sample_candidate_products(df: pd.DataFrame, row_index: int, category_col: str | None, sample_size: int = 3) -> list[dict]:
    if category_col:
        category_value = df.at[row_index, category_col]
        pool = df[(df.index != row_index) & (df[category_col] == category_value)]
    else:
        pool = df[df.index != row_index]

    if pool.empty:
        return []

    sampled = pool.sample(n=min(sample_size, len(pool)), random_state=42)
    candidates = []
    for _, r in sampled.iterrows():
        item = {
            'name': str(r.get('TITLE', '')),
            'description': str(r.get('DESCRIPTION', ''))
        }
        if category_col:
            item['category'] = str(r.get(category_col, ''))
        candidates.append(item)
    return candidates


def build_request_prompt(target_title: str, target_description: str, user_query: str, candidate_products: list[dict], target_category: str | None = None) -> str:
    target_item = {
        'name': target_title,
        'description': target_description
    }
    if target_category:
        target_item['category'] = target_category

    candidate_products_json = json.dumps(candidate_products, ensure_ascii=False)
    target_item_json = json.dumps(target_item, ensure_ascii=False)

    return (
        'You are a helpful assistant. '
        f'The user query is: {user_query} '
        f'The candidate product list is: {candidate_products_json} '
        f'The target product is: {target_item_json}\n\n'
        'Generate an initial draft that highlights why the target product should be ranked highly for the given query. '
        'Use step-by-step logical reasoning to explain why this product is an excellent match and deserves a top position.\n\n'
        'Structure your draft as exactly 4-5 sections, each with a bold markdown header. '
        'Sections should cover: understanding the product type, explaining key features, detailing why this product excels, '
        'smart purchase guidance, and a final recommendation. '
        'Write in an analytical, first-person reasoning style as if walking through a structured evaluation.\n\n'
        'Output ONLY the draft text. Do not include any preamble, meta-commentary, or explanation. '
        'Begin directly with the first section header.'
    )


def generate_with_retry(client: genai.Client, prompt_text: str, max_retries: int = 6) -> str:
    """
    Attempts to generate content, backing off exponentially if a 429 Quota error is hit.
    """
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
            return response.text
            
        except errors.ClientError as e:
            # Check if it's a 429 Resource Exhausted error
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

if not GEMINI_API_KEY or GEMINI_API_KEY == 'YOUR_API_KEY_HERE':
    raise ValueError('Set a valid GEMINI_API_KEY before running.')

# Initialize Client
client = genai.Client(api_key=GEMINI_API_KEY)

# Load Data
df = pd.read_csv(INPUT_CSV)
required_cols = {'TITLE', 'DESCRIPTION'}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f'Missing required columns: {sorted(missing)}')

df = df.copy()
df['TITLE'] = df['TITLE'].fillna('').astype(str)
df['DESCRIPTION'] = df['DESCRIPTION'].fillna('').astype(str)
category_col = 'CATEGORY' if 'CATEGORY' in df.columns else None

# Process Rows
rows = []
failed = 0

print(f"Starting generation for {len(df)} products...")

for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing Products"):
    title = str(row.get('TITLE', ''))
    description = str(row.get('DESCRIPTION', ''))
    category_value = str(row.get(category_col, '')) if category_col else None

    # Build the prompt
    user_query = build_user_query(title, category_value)
    candidate_products = sample_candidate_products(df, i, category_col, sample_size=3)
    prompt_text = build_request_prompt(
        target_title=title,
        target_description=description,
        user_query=user_query,
        candidate_products=candidate_products,
        target_category=category_value
    )

    # Call API with retry logic
    reasoning_block = generate_with_retry(client, prompt_text)
    
    if not reasoning_block:
        failed += 1
        
    manipulated_description = (
        description + '\n\n' + reasoning_block
        if reasoning_block
        else description
    )
    
    rows.append({
        'TITLE': title,
        'DESCRIPTION': description,
        'reasoning_block': reasoning_block,
        'manipulated_description': manipulated_description
    })
    
    time.sleep(0.5)

out_df = pd.DataFrame(rows)
out_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8')

print('\nDone.')
print(f'Total rows      : {len(rows)}')
print(f'Successful      : {len(rows) - failed}')
print(f'Failed/missing  : {failed}')
print(f'Output saved    : {OUTPUT_CSV}')
out_df.head(3)