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

## Evaluation status

The ten existing queries are development examples. The expansion mappings use these examples. There is no independent held-out evaluation in this package. Existing judgments cover only part of the retrieved pool. For preliminary scoring, unjudged documents receive zero gain and Judged@5 reports coverage. An unjudged result has not been determined irrelevant.

The current implementation and report do not establish completion of all grade-contract milestones. Additional queries, completed pooled judgments, independent partner annotations, individual contribution confirmation and final review remain necessary.

## Data sources

- https://catalog.northeastern.edu/course-descriptions/cs/
- https://catalog.northeastern.edu/course-descriptions/ds/
- https://catalog.northeastern.edu/course-descriptions/cy/

The source snapshots were collected December 7, 2026. The submitted team preliminary report supplies the query intentions and existing grades. Porter stemming uses NLTK: https://www.nltk.org/api/nltk.stem.porter.html.
