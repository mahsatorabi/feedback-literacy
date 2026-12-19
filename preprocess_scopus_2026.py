import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from spacy.lang.en.stop_words import STOP_WORDS
from nltk.stem import WordNetLemmatizer

BASE = Path(__file__).resolve().parent
INPUT_CSV = BASE / 'data.csv'
INPUT_INFO = BASE / 'info.xlsx'
OUTPUT_ALL = BASE / 'data_preprocessed.csv'
OUTPUT_CORE = BASE / 'data_preprocessed_core.csv'
OUTPUT_SUMMARY = BASE / 'preprocessing_summary.json'

MOJIBAKE_MAP = {
    'ï¿½': "'",
    'â€™': "'",
    'â€˜': "'",
    'â€“': '-',
    'â€”': '-',
    'â€œ': '"',
    'â€\x9d': '"',
    'Ã©': 'é',
    'Ã¨': 'è',
    'Ã¡': 'á',
    'Ã³': 'ó',
    'Ãº': 'ú',
    'Ã±': 'ñ',
    'Ã¼': 'ü',
    'Ã¶': 'ö',
    'Â ': ' ',
}

CANONICAL_PHRASES = {
    'teacher feedback literacy': 'teacher_feedback_literacy',
    'teachers feedback literacy': 'teacher_feedback_literacy',
    'student feedback literacy': 'student_feedback_literacy',
    'students feedback literacy': 'student_feedback_literacy',
    'ai feedback literacy': 'ai_feedback_literacy',
    'feedback literacies': 'feedback_literacy',
    'feedback literacy': 'feedback_literacy',
    'large language models': 'large_language_model',
    'large language model': 'large_language_model',
    'generative artificial intelligence': 'generative_ai',
    'generative ai': 'generative_ai',
    'artificial intelligence': 'artificial_intelligence',
    'self regulated learning': 'self_regulation',
    'self-regulation': 'self_regulation',
    'self regulation': 'self_regulation',
    'self efficacy': 'self_efficacy',
    'self-efficacy': 'self_efficacy',
    'automated feedback': 'automated_feedback',
    'peer feedback': 'peer_feedback',
    'teacher feedback': 'teacher_feedback',
    'feedback uptake': 'feedback_uptake',
    'feedback engagement': 'feedback_engagement',
    'feed forward': 'feedforward',
    'assessment for learning': 'assessment_for_learning',
    'formative assessment': 'formative_assessment',
}

NEGATIONS = {'no', 'not', 'nor', 'never', 'without', 'cannot', 'neither', 'few', 'less', 'lack', 'lacking'}
DOMAIN_KEEP = {
    'feedback', 'literacy', 'literacies', 'student', 'students', 'teacher', 'teachers', 'peer', 'peers',
    'assessment', 'learning', 'teaching', 'education', 'educational', 'university', 'school', 'classroom',
    'self', 'regulation', 'agency', 'agentic', 'autonomy', 'equity', 'inequity', 'inclusive', 'inclusion',
    'justice', 'culture', 'cultural', 'context', 'contexts', 'emotion', 'emotions', 'affect', 'affective',
    'trust', 'ethic', 'ethics', 'ethical', 'uptake', 'dialogic', 'dialogue', 'generative', 'clinical',
    'medical', 'nursing', 'health', 'professional', 'writing', 'language', 'scale', 'measurement',
    'validity', 'reliability', 'experiment', 'longitudinal', 'review', 'ai', 'gpt', 'llm', 'llms',
    'algorithm', 'algorithmic', 'digital', 'technology', 'technological', 'power', 'identity',
}

EXTRA_STOP = {
    'also', 'however', 'moreover', 'furthermore', 'therefore', 'thus', 'yet', 'still', 'often',
    'may', 'might', 'could', 'would', 'should', 'like', 'well', 'much', 'many', 'several', 'various',
    'etc', 'et', 'al', 'eg', 'ie', 'aim', 'aims', 'purpose', 'study', 'studies', 'article', 'paper',
    'research', 'findings', 'result', 'results', 'analysis', 'approach', 'method', 'methods',
    'significant', 'significantly', 'suggest', 'suggests', 'indicate', 'indicates', 'show', 'shows',
    'shown', 'report', 'reports', 'reported', 'based', 'using', 'used', 'use', 'uses', 'across',
    'within', 'among', 'between', 'including', 'include', 'includes', 'included', 'regarding',
    'respectively', 'particularly', 'specifically', 'generally', 'overall', 'important', 'role',
    'new', 'first', 'one', 'two', 'three', 'level', 'levels', 'data', 'sample', 'participants',
    'title', 'abstract', 'author', 'authors', 'keyword', 'keywords', 'index',
}

STOP = (set(STOP_WORDS) - NEGATIONS - DOMAIN_KEEP) | EXTRA_STOP

DOMAIN_PATTERNS = {
    'engineering_information_theory': r'gaussian|channel capacity|information theory|beamform|wireless|quantum|thermodynamic|mimo|signal transduction|additive noise|entropy|circuit|control system',
    'health_professional': r'medical|clinical|nursing|health profession|surgical|dental|physician|resident|simulation|patient|healthcare',
    'language_applied_linguistics': r'\befl\b|\bl2\b|second language|academic writing|applied linguistics|language learning|language teaching|writing feedback|english writing',
    'education_general': r'higher education|university|classroom|school|teacher|student|curriculum|assessment|pedagog|learning analytics|higher education',
    'technology_ai': r'artificial intelligence|chatgpt|generative ai|machine learning|automated feedback|intelligent tutoring|large language model|learning technology|digital feedback',
}

CONCEPT_PATTERNS = {
    'feedback_literacy': r'feedback[\s-]+literac',
    'teacher_feedback_literacy': r'teacher.?s?[\s-]+feedback[\s-]+literac',
    'ai_feedback_literacy': r'\b(ai|artificial intelligence|generative ai|chatgpt|llm)[\s-]+feedback[\s-]+literac',
    'ai_related': r'\b(ai|artificial intelligence|generative ai|genai|chatgpt|gpt-?4|large language model|llms?|machine learning|automated feedback|intelligent tutoring)\b',
    'peer_feedback': r'\bpeer[\s-]+feedback\b|\bpeer[\s-]+assessment\b',
    'self_regulation': r'\bself[-\s]?regulat\w*|\bagenc\w*|\bagentic\b|\bmetacognit\w*',
    'social_dialogic': r'\bdialog\w*|\brelation\w*|\bsocio[-\s]?emotional\b|\bemotion\w*|\baffect\w*|\btrust\b|\bidentity\b|\bpower\b',
    'equity': r'\bequit\w*|\binequit\w*|\binclus\w*|\bdivers\w*|\bmarginali\w*|\bdisadvantag\w*|\bjustice\b',
    'definition': r'\bdefined as\b|\brefers to\b|\bconceptuali[sz]\w*|\bconceptual framework\b|\bthe concept of\b',
    'measurement': r'\bquestionnaire\b|\bsurvey\b|\bscale\b|\binstrument\b|\bmeasure\w*|\bvalid\w*|\breliab\w*|\bfactor analys\w*|\bstructural equation\b|\bsem\b',
    'experimental': r'\bexperiment\w*|\bquasi[-\s]?experiment\w*|\brandomi[sz]ed\b|\bpre[-\s]?test\b|\bpost[-\s]?test\b|\bintervention\b|\bcontrol group\b',
    'longitudinal': r'\blongitudinal\b|\bcross[-\s]?lagged\b|\bthree[-\s]?wave\b|\btime[-\s]?series\b|\bfollow[-\s]?up\b',
    'review_bibliometric': r'\bbibliometric\b|\bscientometric\b|\bsystematic review\b|\bscoping review\b|\bliterature review\b|\bmeta[-\s]?analysis\b',
}


def clean_text(raw):
    s = '' if pd.isna(raw) else str(raw)
    flags = []

    unescaped = html.unescape(html.unescape(s))
    if unescaped != s:
        flags.append('html_unescaped')
    s = unescaped

    for old, new in MOJIBAKE_MAP.items():
        if old in s:
            s = s.replace(old, new)
            flags.append('mojibake_repaired')

    if any(marker in s for marker in ('Ã', 'Â', 'â€')):
        try:
            fixed = s.encode('cp1252').decode('utf-8')
            if fixed != s:
                s = fixed
                flags.append('mojibake_repaired')
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

    s = unicodedata.normalize('NFKC', s)
    s = s.replace('\u00a0', ' ').replace('\ufeff', ' ')
    s = re.sub(r'<[^<>]+>', ' ', s)
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b', ' ', s)

    before = s
    s = re.sub(r'\s*©\s*\d{4}.*$', ' ', s, flags=re.I | re.S)
    s = re.sub(r'\s*All rights reserved.*$', ' ', s, flags=re.I | re.S)
    s = re.sub(r'\s*Published by .*$', ' ', s, flags=re.I | re.S)
    s = re.sub(r'\s*(?:Taylor & Francis Group|Informa UK Limited|Elsevier B\.V\.|Springer Nature|Frontiers Media S\.A\.).*$', ' ', s, flags=re.I | re.S)
    s = re.sub(r'\bAbstract available\b', ' ', s, flags=re.I)
    if s != before:
        flags.append('boilerplate_removed')

    s = re.sub(r'\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s, flags


def clean_keyword_field(raw):
    if pd.isna(raw) or not str(raw).strip():
        return '', []
    parts = re.split(r';', str(raw))
    cleaned = []
    flags = []
    for part in parts:
        value, part_flags = clean_text(part)
        if value:
            cleaned.append(value)
        flags.extend(part_flags)
    return '; '.join(cleaned), flags


def canonicalize(text):
    for phrase, replacement in sorted(CANONICAL_PHRASES.items(), key=lambda x: len(x[0]), reverse=True):
        text = re.sub(r'\b' + re.escape(phrase) + r'\b', replacement, text, flags=re.I)
    return text


LEMMATIZER = WordNetLemmatizer()


def lemmatize(text):
    tokens = []
    for raw_token in re.findall(r"[A-Za-z][A-Za-z\-']*", text.lower()):
        token = raw_token.strip("-'")
        if len(token) < 2 or token.isdigit():
            continue
        lemma = LEMMATIZER.lemmatize(token)
        if lemma in STOP and lemma not in NEGATIONS and lemma not in DOMAIN_KEEP:
            continue
        tokens.append(lemma)
    return canonicalize(' '.join(tokens)).split()


def join_frequent_phrases(token_lists, min_count=8, passes=2):
    current = [list(tokens) for tokens in token_lists]
    for _ in range(passes):
        counts = Counter()
        for tokens in current:
            for left, right in zip(tokens, tokens[1:]):
                counts[(left, right)] += 1
        joined = []
        for tokens in current:
            out = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and counts[(tokens[i], tokens[i + 1])] >= min_count:
                    out.append(tokens[i] + '_' + tokens[i + 1])
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            joined.append(out)
        current = joined
    return current


def near_duplicate_pairs(texts, threshold=0.94, block=400):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.6,
        max_features=60000,
        sublinear_tf=True,
        strip_accents='unicode',
    )
    matrix = vectorizer.fit_transform(texts)
    pairs = set()
    n = matrix.shape[0]
    for start in range(0, n, block):
        stop = min(start + block, n)
        sims = (matrix[start:stop] @ matrix.T).tocsr()
        for local_i in range(stop - start):
            row = sims.getrow(local_i)
            if row.nnz == 0:
                continue
            cols = row.indices
            values = row.data
            mask = values >= threshold
            for col, value in zip(cols[mask], values[mask]):
                gi = start + local_i
                gj = int(col)
                if gj <= gi:
                    continue
                pairs.add((gi, gj, round(float(value), 4)))
    return sorted(pairs)


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def union(parent, x, y):
    rx, ry = find(parent, x), find(parent, y)
    if rx != ry:
        parent[ry] = rx


def main():
    print('Loading data...', flush=True)
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)
    info = pd.read_excel(INPUT_INFO, dtype=str)
    search_query = str(info.iloc[0, 1]) if len(info) else ''
    search_date = str(info.iloc[1, 1]) if len(info) > 1 else ''

    print('Cleaning text fields...', flush=True)
    cleaned_fields = {}
    flag_lists = defaultdict(list)
    for column in ['Title', 'Abstract', 'Author Keywords', 'Index Keywords']:
        values = []
        flags = []
        for raw in df[column]:
            if 'Keywords' in column:
                value, row_flags = clean_keyword_field(raw)
            else:
                value, row_flags = clean_text(raw)
            values.append(value)
            flags.append(row_flags)
        cleaned_fields[column] = values
        flag_lists[column] = flags

    for column, values in cleaned_fields.items():
        df[column.replace(' ', '_') + '_clean'] = values

    all_flags = []
    for i in range(len(df)):
        row_flags = set()
        for column in flag_lists:
            row_flags.update(flag_lists[column][i])
        all_flags.append(';'.join(sorted(row_flags)))
    df['preprocessing_flags'] = all_flags

    df['text_for_embedding'] = (
        'Title: ' + df['Title_clean'] + '. Abstract: ' + df['Abstract_clean']
        + '. Author keywords: ' + df['Author_Keywords_clean']
        + '. Index keywords: ' + df['Index_Keywords_clean']
    ).str.strip()
    df['text_for_similarity'] = (df['Title_clean'] + '. ' + df['Abstract_clean']).str.strip()
    df['year_n'] = pd.to_numeric(df['Year'], errors='coerce')
    df['cited_by_n'] = pd.to_numeric(df['Cited by'], errors='coerce').fillna(0)
    df['abstract_word_count'] = df['Abstract_clean'].str.split().str.len().fillna(0).astype(int)
    df['language_is_english'] = df['Language of Original Document'].str.contains('English', case=False, na=False)

    df['year_band'] = pd.cut(
        df['year_n'],
        bins=[0, 2021, 2023, 2024, 2026, 2100],
        labels=['<=2021', '2022-2023', '2024', '2025-2026', '2027'],
    ).astype(str)

    print('Lemmatizing and detecting phrases...', flush=True)
    lemma_tokens = [lemmatize(text) for text in df['text_for_embedding'].tolist()]
    phrase_tokens = join_frequent_phrases(lemma_tokens)
    df['lemma_text'] = [' '.join(tokens) for tokens in lemma_tokens]
    df['phrase_text'] = [' '.join(tokens) for tokens in phrase_tokens]

    print('Classifying corpus scope, domains, and concepts...', flush=True)
    full_text = df['text_for_embedding'].str.lower()
    df['scope'] = np.where(full_text.str.contains(r'feedback[\s-]+literac', regex=True, na=False), 'core_feedback_literacy', 'broad_search')

    domain_tags = []
    domain_primary = []
    for text in full_text:
        tags = [name for name, pattern in DOMAIN_PATTERNS.items() if re.search(pattern, text, flags=re.I)]
        primary = next((name for name in ['engineering_information_theory', 'health_professional', 'language_applied_linguistics', 'education_general', 'technology_ai'] if name in tags), 'other')
        domain_tags.append(';'.join(tags))
        domain_primary.append(primary)
    df['domain_tags'] = domain_tags
    df['domain_primary'] = domain_primary
    df['engineering_noise'] = df['domain_tags'].str.contains('engineering_information_theory', na=False)

    concept_tags = []
    for text in full_text:
        tags = [name for name, pattern in CONCEPT_PATTERNS.items() if re.search(pattern, text, flags=re.I | re.S)]
        concept_tags.append(';'.join(tags))
    df['concept_tags'] = concept_tags

    print('Deduplicating exact and near duplicates...', flush=True)
    doi_key = df['DOI'].str.lower().str.replace(r'^https?://(?:dx\.)?doi\.org/', '', regex=True)
    doi_key = doi_key.str.replace(r'^doi:\s*', '', regex=True).str.strip()
    title_key = df['Title_clean'].str.lower().str.replace(r'[^a-z0-9]+', '', regex=True)
    base_key = np.where(doi_key.ne(''), 'doi:' + doi_key, 'title:' + title_key)
    key_counts = Counter(base_key)
    exact_group_ids = {key: f'E{i:05d}' for i, key in enumerate(sorted(k for k, v in key_counts.items() if v > 1), 1)}
    df['exact_dup_group'] = [exact_group_ids.get(key, '') for key in base_key]

    parent = list(range(len(df)))
    for key, group in df[df['exact_dup_group'] != ''].groupby('exact_dup_group'):
        positions = group.index.tolist()
        for pos in positions[1:]:
            union(parent, positions[0], pos)

    pairs = near_duplicate_pairs(df['text_for_similarity'].tolist())
    for left, right, similarity in pairs:
        union(parent, left, right)

    groups = defaultdict(list)
    for pos in range(len(df)):
        groups[find(parent, pos)].append(pos)

    near_group_ids = {}
    canonical_positions = set()
    for members in groups.values():
        if len(members) < 2:
            canonical_positions.add(members[0])
            continue
        gid = f'N{len(near_group_ids) + 1:05d}'
        near_group_ids[gid] = members
        ranked = sorted(members, key=lambda p: (len(df.at[p, 'text_for_embedding']), df.at[p, 'cited_by_n'], -df.at[p, 'year_n']), reverse=True)
        canonical_positions.add(ranked[0])

    df['near_dup_group'] = ''
    for gid, members in near_group_ids.items():
        for pos in members:
            df.at[pos, 'near_dup_group'] = gid
    df['duplicate_group_size'] = [len(groups[find(parent, pos)]) for pos in range(len(df))]
    df['duplicate_canonical'] = [pos in canonical_positions for pos in range(len(df))]

    df['include_in_analysis'] = (
        df['scope'].eq('core_feedback_literacy')
        & df['language_is_english']
        & ~df['engineering_noise']
        & df['abstract_word_count'].ge(80)
        & df['year_n'].le(2026)
        & df['duplicate_canonical']
    )
    df['search_query'] = search_query
    df['search_date'] = search_date

    ordered_columns = [
        'EID', 'DOI', 'Title', 'Year', 'Source title', 'Abstract', 'Author Keywords', 'Index Keywords',
        'Cited by', 'Language of Original Document', 'Document Type', 'Open Access', 'EID',
    ]
    output_columns = [col for col in df.columns if col not in {'_dup_order'}]
    df[output_columns].to_csv(OUTPUT_ALL, index=False, encoding='utf-8-sig')
    core_df = df[df['include_in_analysis']].copy()
    core_df[output_columns].to_csv(OUTPUT_CORE, index=False, encoding='utf-8-sig')

    summary = {
        'input_rows': int(len(df)),
        'unique_eid': int(df['EID'].nunique()),
        'unique_doi_nonempty': int(df.loc[doi_key.ne(''), 'DOI'].nunique()),
        'core_feedback_literacy_rows': int(df['scope'].eq('core_feedback_literacy').sum()),
        'analysis_ready_core_rows': int(core_df.shape[0]),
        'broad_search_rows': int(df['scope'].eq('broad_search').sum()),
        'exact_duplicate_groups': int(len(exact_group_ids)),
        'exact_duplicate_rows': int(df['exact_dup_group'].ne('').sum()),
        'near_duplicate_pairs_above_0_94': int(len(pairs)),
        'combined_duplicate_groups': int(len(near_group_ids)),
        'engineering_noise_rows': int(df['engineering_noise'].sum()),
        'non_english_rows': int((~df['language_is_english']).sum()),
        'short_abstract_rows': int(df['abstract_word_count'].lt(80).sum()),
        'mojibake_repaired_rows': int(df['preprocessing_flags'].str.contains('mojibake_repaired').sum()),
        'boilerplate_removed_rows': int(df['preprocessing_flags'].str.contains('boilerplate_removed').sum()),
        'html_unescaped_rows': int(df['preprocessing_flags'].str.contains('html_unescaped').sum()),
        'year_min': int(df['year_n'].min()),
        'year_max': int(df['year_n'].max()),
        'rows_2027': int(df['year_n'].eq(2027).sum()),
        'year_band_counts': {str(k): int(v) for k, v in df['year_band'].value_counts().sort_index().items()},
        'domain_primary_counts': {str(k): int(v) for k, v in df['domain_primary'].value_counts().items()},
        'concept_tag_counts': {str(k): int(v) for k, v in Counter(tag for tags in df['concept_tags'] for tag in str(tags).split(';') if tag).items()},
        'outputs': {'all': OUTPUT_ALL, 'core': OUTPUT_CORE},
    }
    with open(OUTPUT_SUMMARY, 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
