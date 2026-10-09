"""Validate, filter, and summarize human-reviewed Gold QA datasets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    'id', 'question', 'reference_answer', 'relevant_chunk_ids',
    'source_filename', 'source_page', 'difficulty', 'query_type', 'reviewed',
}
DIFFICULTIES = {'easy', 'medium', 'hard'}
QUERY_TYPES = {
    'semantic', 'exact_term', 'acronym', 'number',
    'multi_evidence', 'paraphrase', 'follow_up',
}
OFFICIAL_MINIMUM = 50


def validate_gold_row(row: dict[str, Any], line_number: int = 0) -> None:
    missing = REQUIRED_FIELDS - set(row)
    if missing:
        raise ValueError(f'line {line_number}: missing fields {sorted(missing)}')
    if not isinstance(row['reviewed'], bool):
        raise ValueError(f'line {line_number}: reviewed must be boolean')
    if row['difficulty'] not in DIFFICULTIES:
        raise ValueError(f'line {line_number}: invalid difficulty')
    if row['query_type'] not in QUERY_TYPES:
        raise ValueError(f'line {line_number}: invalid query_type')
    if not isinstance(row['relevant_chunk_ids'], list) or not row['relevant_chunk_ids']:
        raise ValueError(f'line {line_number}: relevant_chunk_ids must be non-empty')
    for field in ('id', 'question', 'reference_answer', 'source_filename'):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f'line {line_number}: {field} must be non-empty text')


def load_reviewed_gold(path: Path) -> tuple[list[dict[str, Any]], int]:
    reviewed: list[dict[str, Any]] = []
    skipped = 0
    identifiers: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        validate_gold_row(row, line_number)
        if row['id'] in identifiers:
            raise ValueError(f'line {line_number}: duplicate id {row["id"]}')
        identifiers.add(row['id'])
        if row['reviewed'] is True:
            reviewed.append(row)
        else:
            skipped += 1
    return reviewed, skipped


def benchmark_status(reviewed_count: int) -> str:
    return 'OFFICIAL_LOCAL_BENCHMARK' if reviewed_count >= OFFICIAL_MINIMUM else 'PRELIMINARY'


def dataset_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'total_reviewed': len(rows),
        'benchmark_status': benchmark_status(len(rows)),
        'difficulty': dict(sorted(Counter(row['difficulty'] for row in rows).items())),
        'query_type': dict(sorted(Counter(row['query_type'] for row in rows).items())),
        'source': dict(sorted(Counter(row['source_filename'] for row in rows).items())),
    }


def write_stats_report(stats: dict[str, Any], path: Path) -> None:
    lines = [
        '# Gold Dataset Statistics', '',
        f"- Reviewed QA: {stats['total_reviewed']}",
        f"- Status: **{stats['benchmark_status']}**", '',
    ]
    for section in ('difficulty', 'query_type', 'source'):
        lines.extend([f'## {section.replace("_", " ").title()}', ''])
        values = stats[section]
        lines.extend(f'- `{name}`: {count}' for name, count in values.items())
        lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def export_review_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = sorted(REQUIRED_FIELDS | {'review_notes'})
    with path.open('w', newline='', encoding='utf-8-sig') as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output['relevant_chunk_ids'] = json.dumps(output['relevant_chunk_ids'], ensure_ascii=False)
            output.setdefault('review_notes', '')
            writer.writerow(output)


def main() -> None:
    parser = argparse.ArgumentParser(description='Validate human-reviewed Gold QA JSONL')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--reviewed-output', type=Path)
    parser.add_argument('--stats-output', type=Path, default=Path('GOLD_DATASET_STATS.md'))
    parser.add_argument('--review-csv', type=Path)
    args = parser.parse_args()
    rows, skipped = load_reviewed_gold(args.input)
    if args.reviewed_output:
        args.reviewed_output.parent.mkdir(parents=True, exist_ok=True)
        args.reviewed_output.write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    if args.review_csv:
        export_review_csv(rows, args.review_csv)
    stats = dataset_stats(rows)
    stats['unreviewed_skipped'] = skipped
    write_stats_report(stats, args.stats_output)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == '__main__':
    main()
