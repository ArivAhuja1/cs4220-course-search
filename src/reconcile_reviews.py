"""Calculate agreement from the two independently completed reviewer files."""
from pathlib import Path
from collections import Counter
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'Results' / 'Extended'


def read_ratings(name):
    path = DIRECTORY / f'{name}_independent_review.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    ratings = {}
    for row in rows:
        if row['grade'].strip() not in {'0', '1', '2'}:
            raise ValueError(f"{name}: enter 0, 1 or 2 for {row['query_id']} / {row['course_id']}")
        key = (row['query_id'], row['course_id'])
        if key in ratings:
            raise ValueError(f'Duplicate rating: {key}')
        ratings[key] = int(row['grade'])
    return ratings


def main():
    ariv = read_ratings('ariv')
    shivaan = read_ratings('shivaan')
    if set(ariv) != set(shivaan) or len(ariv) != 100:
        raise ValueError('Both reviewers must rate the same 100 query-course pairs.')
    count = len(ariv)
    observed = sum(ariv[key] == shivaan[key] for key in ariv) / count
    left, right = Counter(ariv.values()), Counter(shivaan.values())
    chance = sum(left[grade] * right[grade] for grade in range(3)) / count**2
    kappa = (observed-chance)/(1-chance) if chance < 1 else None
    disagreements = [
        {'query_id': query, 'course_id': course,
         'ariv_grade': ariv[(query,course)], 'shivaan_grade': shivaan[(query,course)],
         'resolved_grade': '', 'resolution_reason': ''}
        for query, course in sorted(ariv)
        if ariv[(query,course)] != shivaan[(query,course)]
    ]
    result = {'rated_pairs': count, 'overlapping_queries': len({query for query,_ in ariv}),
              'raw_agreement': observed, 'cohens_kappa': kappa,
              'disagreements': len(disagreements)}
    (DIRECTORY/'agreement.json').write_text(json.dumps(result,indent=2)+'\n')
    with (DIRECTORY/'disagreements.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=[
            'query_id','course_id','ariv_grade','shivaan_grade','resolved_grade','resolution_reason'])
        writer.writeheader()
        writer.writerows(disagreements)
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
