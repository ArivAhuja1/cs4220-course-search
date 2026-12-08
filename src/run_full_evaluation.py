"""Run the expanded comparison with explicit draft judgment provenance."""
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import random
import numpy as np
from run_experiments import BM25, RULES, STOP, metrics, query_terms, read_courses, tokenize

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'Source'
OUTPUT = ROOT / 'Results' / 'Extended'
FEEDBACK_STOP = set('cours student offer introduc topic includ cover opportun studi cs ds cy may also use'.split())
PARAPHRASES = [
    ('P01', 'Q01', 'Find a class where I can create interactive web sites'),
    ('P02', 'Q03', 'How can I turn data into charts that communicate clearly'),
    ('P03', 'Q07', 'I want to learn about internet protocols and how computers communicate'),
    ('P04', 'Q08', 'Find a course on writing phone applications'),
    ('P05', 'Q10', 'I need to manage huge datasets spread across multiple computers'),
]

class LanguageModel:
    def __init__(self, bm25, mu=200):
        self.bm25 = bm25
        self.mu = mu
        self.counts = bm25.counts
        self.lengths = bm25.lengths
        self.collection = Counter()
        for counts in self.counts:
            self.collection.update(counts)
        self.total = sum(self.collection.values())
        self.positions = {course['id']: i for i, course in enumerate(bm25.courses)}

    def log_scores(self, weights):
        scores = np.zeros(len(self.counts))
        for term, weight in weights.items():
            if term not in self.collection:
                continue
            background = self.collection[term] / self.total
            tf = np.array([counts[term] for counts in self.counts])
            scores += weight * np.log((tf + self.mu * background) / (self.lengths + self.mu))
        return scores

    def rank(self, weights):
        if not any(term in self.collection for term in weights):
            return []
        scores = self.log_scores(weights)
        order = np.argsort(-scores, kind='stable')
        return [(self.bm25.courses[int(i)]['id'], float(scores[i])) for i in order]

    def rm3(self, query, feedback_docs=3, feedback_terms=10, original_weight=.5):
        original = Counter(tokenize(query, True))
        initial = self.rank(original)
        if not initial:
            return [], {}
        indices = [self.positions[course] for course, _ in initial[:feedback_docs]]
        log_weights = self.log_scores(original)[indices]
        posterior = np.exp(log_weights - log_weights.max())
        posterior /= posterior.sum()
        relevance = Counter()
        for index, weight in zip(indices, posterior):
            for term, count in self.counts[index].items():
                if len(term) > 2 and not term.isdigit() and term not in FEEDBACK_STOP:
                    relevance[term] += float(weight) * count / self.lengths[index]
        chosen = sorted(relevance, key=lambda term: (-relevance[term], term))[:feedback_terms]
        relevance_total = sum(relevance[term] for term in chosen)
        if not relevance_total:
            return initial, {}
        original_total = sum(original.values())
        mixed = {term: original_weight * count / original_total for term, count in original.items()}
        for term in chosen:
            mixed[term] = mixed.get(term, 0) + (1-original_weight)*relevance[term]/relevance_total
        assert np.isclose(sum(mixed.values()), 1)
        evidence = {'feedback_documents': [course for course, _ in initial[:feedback_docs]],
                    'feedback_terms': {term: float(relevance[term]/relevance_total) for term in chosen},
                    'query_weights': mixed}
        return self.rank(mixed), evidence


def rank_all(courses, queries):
    models = {stem: BM25(courses, stem) for stem in [False, True]}
    lm = LanguageModel(models[True])
    rankings = {name: {} for name in ['BM25_no_stemming','BM25','Expansion_0.25','Expansion_0.50','QL','RM3']}
    feedback = {}
    for query in queries:
        query_id = query['id']
        for name, stem, weight in [('BM25_no_stemming',False,0),('BM25',True,0),
                                    ('Expansion_0.25',True,.25),('Expansion_0.50',True,.5)]:
            rankings[name][query_id] = models[stem].rank(query_terms(query['query'],stem,weight))
        rankings['QL'][query_id] = lm.rank(Counter(tokenize(query['query'], True)))
        rankings['RM3'][query_id], feedback[query_id] = lm.rm3(query['query'])
    return rankings, feedback


def proposed_judgments(queries, rankings, courses):
    anchors = [
        (['CS4550','CS5610'],['CS4530','CS4500','CS5500','DS4200','CS5250']),
        (['CS3200','CS5200','CS7240'],['DS4300','CS4520','CS5520','CS4730']),
        (['DS4200','CS5250','CS7250'],['CS2000','DS4400','DS3500','DS5110','CS7260']),
        (['DS4400','DS5220','DS5230','CS6140','CS6220'],['DS4440','CS4100','CS5100','CS7150','DS4420','CS7140']),
        (['CY2550','CY3740','CY5001','CY5003','CY5010','CY5770','CY6120','CY5130'],['CS4700','CS5700','CY4740','CY6740','CY5150','CY5065','CY4100','CS6760','CY5200']),
        (['CS3650','CS5600','CS6640'],['CS3520','CS3620','CS4730','CS7610','CS5008']),
        (['CS4700','CS3700','CS5700'],['CY4740','CY6740','CY5150','CY2550','CS4730']),
        (['CS4520','CS5520'],['CS3484','CS4530','CS4500','CS5500','CS5345']),
        (['CS4530','CS4500','CS5500','CS6510'],['CS3100','CS5004','CS5010','CS3620']),
        (['DS4300','CS6240','CS7240'],['CS4730','CS7610','CS3200','CS5200','CS6620','CS6650']),
    ]
    ids = sorted(courses)
    rows = []
    for index, query in enumerate(queries):
        if index < 10:
            direct, partial = anchors[index]
        else:
            direct = query['proposed_direct_targets']
            partial = query['proposed_partial_targets']
        assert set(direct + partial) <= set(courses)
        pool = {course for runs in rankings.values() for course, _ in runs[query['id']][:10]}
        pool.update(direct + partial)
        inherited = query.get('judgments', {})
        pool.update(inherited)
        # Guarantee a documented nonrelevant contrast and at least ten candidates.
        distractor = next(course for course in ids if course not in set(direct + partial) and inherited.get(course,0)==0)
        pool.add(distractor)
        for course in ids:
            if len(pool) >= 10:
                break
            pool.add(course)
        for course_id in sorted(pool):
            grade = inherited.get(course_id, 2 if course_id in direct else 1 if course_id in partial else 0)
            if course_id in inherited:
                provenance = 'submitted_preliminary'
                rationale = 'Preserved grade from the submitted preliminary report.'
            elif grade == 2:
                provenance = 'proposed_catalog_assessment'
                rationale = 'Direct catalog coverage of the learning goal described in the narrative.'
            elif grade == 1:
                provenance = 'proposed_catalog_assessment'
                rationale = 'Related background or a narrower component of the stated learning goal.'
            else:
                provenance = 'proposed_catalog_assessment'
                rationale = 'The main catalog topic falls outside the stated learning goal or has only incidental vocabulary overlap.'
            rows.append({'query_id':query['id'],'course_id':course_id,'grade':grade,'provenance':provenance,
                         'review_status':'team_review_pending','rationale':rationale})
    return rows


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_bootstrap(records):
    rng = np.random.default_rng(2026)
    comparisons = {}
    for left, right in [('RM3', 'QL'), ('Expansion_0.50', 'BM25'),
                        ('BM25', 'BM25_no_stemming')]:
        scores = {}
        for method in [left, right]:
            scores[method] = {row['query_id']: row['nDCG@5'] for row in records
                              if row['method'] == method and row['split'] == 'heldout'}
        delta = np.array([scores[left][query] - scores[right][query]
                          for query in sorted(scores[left])])
        samples = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        comparisons[left + '_vs_' + right] = {
            'mean_delta_nDCG@5': float(delta.mean()),
            'bootstrap95': list(map(float, np.quantile(samples, [.025, .975]))),
            'wins': int(sum(delta > 1e-9)),
            'ties': int(sum(abs(delta) <= 1e-9)),
            'losses': int(sum(delta < -1e-9)),
        }
    return {'seed': 2026, 'replicates': 10000,
            'basis': 'provisional catalog judgments', 'comparisons': comparisons}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    queries = json.loads((SOURCE/'queries_extended.json').read_text())
    courses, _ = read_courses()
    lookup = {course['id']:course for course in courses}
    rankings, feedback = rank_all(courses, queries)
    draft = proposed_judgments(queries, rankings, lookup)
    qrels = {query['id']:{} for query in queries}
    for row in draft:
        qrels[row['query_id']][row['course_id']] = row['grade']
    assert len(qrels)==30 and sum(len(values) for values in qrels.values())>=300
    assert all(len(values)>=10 and 0 in values.values() for values in qrels.values())
    write_csv(OUTPUT/'proposed_judgments.csv',draft)
    records = []
    for query in queries:
        for method, runs in rankings.items():
            records.append({'method':method,'query_id':query['id'],'split':query['split'],
                            **metrics(runs[query['id']],qrels[query['id']])})
    write_csv(OUTPUT/'per_query.csv',records)
    (OUTPUT/'uncertainty.json').write_text(json.dumps(paired_bootstrap(records),indent=2)+'\n')
    aggregates = {}
    for split in ['development','heldout','all']:
        aggregates[split] = {}
        for method in rankings:
            values = [r for r in records if r['method']==method and (split=='all' or r['split']==split)]
            aggregates[split][method] = {metric:float(np.mean([r[metric] for r in values]))
                                         for metric in ['P@5','nDCG@5','Judged@5']}
    paraphrase_queries = [{'id':pid,'query':text} for pid,base,text in PARAPHRASES]
    paraphrase_runs, _ = rank_all(courses,paraphrase_queries)
    paraphrase_rows = []
    paraphrase_grade_rows = []
    for pid, base, text in PARAPHRASES:
        combined = {name: dict(runs) for name, runs in rankings.items()}
        for name in combined:
            combined[name][base] = paraphrase_runs[name][pid]
        extra = proposed_judgments(queries, combined, lookup)
        extra_labels = {row['course_id']: row['grade']
                        for row in extra if row['query_id'] == base}
        paraphrase_grade_rows.extend(
            {'paraphrase_id': pid, 'base_query': base, 'course_id': course,
             'grade': grade, 'review_status': 'team_review_pending'}
            for course, grade in sorted(extra_labels.items())
        )
        for method, runs in paraphrase_runs.items():
            score = metrics(runs[pid], extra_labels)
            original = metrics(rankings[method][base], qrels[base])
            paraphrase_rows.append({
                'paraphrase_id': pid, 'base_query': base, 'query': text,
                'method': method, **score,
                'base_nDCG@5': original['nDCG@5'],
                'delta_nDCG@5': score['nDCG@5'] - original['nDCG@5'],
            })
    write_csv(OUTPUT/'paraphrases.csv',paraphrase_rows)
    write_csv(OUTPUT/'paraphrase_judgments.csv',paraphrase_grade_rows)
    (OUTPUT/'paraphrase_rankings.json').write_text(json.dumps(paraphrase_runs,indent=2)+'\n')
    # Reviewer copies hide all old and proposed grades, as well as method IDs.
    overlap_ids = ['Q01','Q03','Q05','Q07','Q09','Q11','Q15','Q20','Q25','Q30']
    review_rows = []
    for query in queries:
        if query['id'] not in overlap_ids:
            continue
        candidates = sorted(qrels[query['id']])
        random.Random(4180+int(query['id'][1:])).shuffle(candidates)
        for course_id in candidates[:10]:
            course=lookup[course_id]
            review_rows.append({'query_id':query['id'],'query':query['query'],'narrative':query['narrative'],
                                'course_id':course_id,'title':course['title'],'description':course['description'],
                                'grade':'','reason':''})
    assert len(review_rows)==100
    for name,seed in [('ariv',2026),('shivaan',4220)]:
        shuffled=list(review_rows)
        random.Random(seed).shuffle(shuffled)
        review_path = OUTPUT / f'{name}_independent_review.csv'
        if not review_path.exists():
            write_csv(review_path, shuffled)
    review_counts = {}
    for name in ['ariv', 'shivaan']:
        with (OUTPUT / f'{name}_independent_review.csv').open(newline='') as stream:
            review_counts[name] = sum(row['grade'].strip() in {'0', '1', '2'} for row in csv.DictReader(stream))
    counts=Counter(row['provenance'] for row in draft)
    result={'created_at':datetime.now(ZoneInfo('America/New_York')).isoformat(),'courses':len(courses),
            'queries':30,'development_queries':10,'heldout_queries':20,'draft_judgments':len(draft),
            'judgment_provenance':dict(counts),'judgment_status':'proposed catalog assessments require team review',
            'independent_review_pairs':100,'independent_review_queries':10,'independent_ratings_received':sum(review_counts.values()),
            'reviewer_completed_pairs':review_counts,
            'agreement_status':'waiting_for_two_completed_reviewer_files','paraphrases':5,
            'methods':aggregates,'rm3_settings':{'mu':200,'feedback_docs':3,'feedback_terms':10,'original_weight':.5},
            'rules_sha256':hashlib.sha256(json.dumps(RULES).encode()).hexdigest(),
            'freeze':json.loads((SOURCE/'evaluation_freeze.json').read_text()),
            'legacy_grade_threshold':{'queries':30,'minimum_pairs_per_query':min(map(len,qrels.values()))}}
    (OUTPUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (OUTPUT/'rankings.json').write_text(json.dumps(rankings,indent=2)+'\n')
    (OUTPUT/'rm3_feedback.json').write_text(json.dumps(feedback,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
