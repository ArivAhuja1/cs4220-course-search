# Northeastern Course Search

CS 4220 project by Ariv Ahuja and Shivaan Sharma.

This prototype ranks 158 Computer Science, Data Science and Cybersecurity courses from Northeastern’s 2026–2027 catalog. It compares BM25 without stemming, BM25 with Porter stemming, and weighted query expansion at 0.25 and 0.50.

## Run the experiment

Python 3.13 was used for the recorded run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_experiments.py
```

The saved source pages allow reproduction without fetching the current catalog. Results are written under `Results`.

## Files

- `Source/courses.json` contains full catalog descriptions and original source links.
- `Source/evaluation.json` preserves the ten queries, narratives and 46 grades from the submitted preliminary report.
- `Results/per_query.csv` records metrics for each query and method.
- `Results/rankings.json` contains all positive-score ranked results.
- `Results/summary.json` records averaged results, settings and source hashes.
- `Results/judgment_pool_for_review.csv` contains 180 unique query-course pairs pooled from all four methods. Separate reviewer and resolved-grade columns are intentionally empty.

## Expanded evaluation

Run the 30-query comparison with:

```bash
python src/run_full_evaluation.py
```

Results are saved under `Results/Extended`. This run compares the original four BM25 settings, a Dirichlet-smoothed query-likelihood control and RM3. It uses 10 development queries and 20 additional prospective test queries, 654 draft query-course assessments, and five paraphrases. Every query has at least 17 candidates. The rules and query split are dated and frozen in `Source/evaluation_freeze.json`.

The 46 original grades are preserved. The 608 added catalog assessments are proposed labels for team review. They are identified by provenance in `proposed_judgments.csv`. The reported expanded scores use these draft grades.

Each teammate has a blinded file containing the same 100 pairs across 10 queries. Complete the grade and reason columns separately before comparing decisions. Rerunning the retrieval experiment preserves these reviewer files.

```bash
python src/reconcile_reviews.py
```

This computes agreement from the two completed reviewer files and saves disagreements for resolution. See `Results/Extended/REVIEW_INSTRUCTIONS.txt`.

## Data sources

- https://catalog.northeastern.edu/course-descriptions/cs/
- https://catalog.northeastern.edu/course-descriptions/ds/
- https://catalog.northeastern.edu/course-descriptions/cy/

The source snapshots were collected December 7, 2026. The submitted preliminary report supplies the original queries and 46 grades. Porter stemming uses NLTK: https://www.nltk.org/api/nltk.stem.porter.html.

RM3 follows the query-likelihood posterior, relevance model and original-query interpolation described in section 2 of Rahimi and Yang (TREC 2016): https://trec.nist.gov/pubs/trec25/papers/georgetown-DD.pdf.
