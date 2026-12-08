"""Reproduce catalog retrieval experiments from the saved source pages."""
from pathlib import Path
from collections import Counter
from time import perf_counter
import csv
import hashlib
import json
import math
import re
import platform
import numpy as np
from lxml import html
from nltk.stem import PorterStemmer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'Source'
RESULTS = ROOT / 'Results'
RESULTS.mkdir(exist_ok=True)
STEMMER = PorterStemmer()
STOP = set('i me my to how do does the a an and of for in with what want learn teach can about that across'.split())

def tokenize(text, stem=True):
    text = text.lower().replace('websites', 'web sites').replace('website', 'web site')
    words = [w for w in re.findall(r'[a-z0-9]+', text) if w not in STOP]
    return [STEMMER.stem(w) for w in words] if stem else words


def read_courses():
    courses = {}
    excluded = []
    exclusions = r'thesis|dissertation|directed study|independent study|transfer credit|co-op|cooperative education|research|special topics|selected topics|seminar|recitation|lab for|project [1234]$|career|professional development|teaching experience|internship'
    for department in ['cs', 'ds', 'cy']:
        tree = html.fromstring((SOURCE / f'{department}.html').read_bytes())
        for block in tree.xpath('//div[@class="courseblock"]'):
            title_nodes = block.xpath('.//p[contains(@class,"courseblocktitle")]')
            desc_nodes = block.xpath('.//p[contains(@class,"cb_desc")]')
            if not title_nodes or not desc_nodes:
                continue
            heading = ' '.join(title_nodes[0].text_content().split())
            match = re.match(r'([A-Z]+)\s+(\d{4})\.\s+(.*?)\.\s+\(', heading)
            if not match:
                continue
            dept, number, title = match.groups()
            description = ' '.join(desc_nodes[0].text_content().split())
            course_id = dept + number
            record = {'id': course_id, 'code': f'{dept} {number}', 'title': title,
                      'level': 'undergraduate' if int(number) < 5000 else 'graduate',
                      'description': description,
                      'source_url': f'https://catalog.northeastern.edu/course-descriptions/{department}/'}
            if re.search(exclusions, title.lower()) or len(description.split()) < 20:
                excluded.append(record)
            else:
                courses[course_id] = record
    return sorted(courses.values(), key=lambda x: x['id']), excluded

# Exact relevance grades in the submitted nine-page preliminary report.
QRELS = [
    [('CS4550',2),('CS4530',1),('DS4200',1),('CS4700',0),('CS3650',0)],
    [('CS3200',2),('DS4300',1),('CS4520',1),('CS4120',0),('DS4200',0)],
    [('DS4200',2),('CS2000',1),('DS4400',1),('CS4300',0),('CS3000',0)],
    [('DS4400',2),('DS4440',1),('CS4100',1),('CS3100',0),('CY2550',0)],
    [('CY2550',2),('CY3740',2),('CS4700',1),('CY4170',0)],
    [('CS3650',2),('CS3520',1),('CS4730',1),('CS4520',0)],
    [('CS4700',2),('CS3700',2),('CY4740',1),('CS3000',0)],
    [('CS4520',2),('CS3484',1),('CS4530',1),('CS4610',0),('CY4760',0)],
    [('CS4530',2),('CS4500',2),('CS3100',1),('CS4150',0),('DS4400',0)],
    [('DS4300',2),('CS4730',1),('CS3200',1),('CS3000',0)],
]
QUERIES = [
 ('I want to learn how to build websites', 'Build interactive websites. Web development is directly relevant. General software engineering or visualization tools may partially help. Network protocols and operating systems do not address the goal.'),
 ('How do I store app data and write SQL queries', 'Learn relational databases and SQL for applications. Related application storage may partly help. Natural-language query processing and visualization are outside the main need.'),
 ('I want to make charts that explain a dataset', 'Communicate data findings through visualizations. Data analysis is related. Graph traversal and graphics rendering are different tasks.'),
 ('Teach me to predict labels and find patterns in data', 'Learn prediction and pattern discovery. Machine learning is directly relevant. Specialized learning courses partly help. Software design patterns do not meet the intent.'),
 ('I want to understand hacking risks and how to protect systems', 'Learn technical attacks, vulnerabilities and defenses. Networking provides background. A legal discussion alone does not satisfy the technical goal.'),
 ('How do operating systems manage memory and threads', 'Understand operating-system mechanisms for memory and concurrency. Language-level threads or distributed coordination only partly cover the goal.'),
 ('How does the internet move data between computers', 'Understand networking protocols and computer communication. Network security is related. General data representation does not explain transport.'),
 ('I want to build an app for my phone', 'Learn phone application development and interfaces. General interface design and software engineering partly help. Mobile robotics and wireless security do not teach phone app development.'),
 ('I want experience building and testing software with a team', 'Learn the collaborative software development process, design and testing. Unrelated classes with team projects do not satisfy the goal.'),
 ('How do I store huge datasets across multiple computers', 'Learn distributed storage for large datasets. Distributed systems and database foundations partly help. Single-machine data representation does not meet the intent.'),
]
# Phrase mappings are derived from the existing development examples.
# These are development rules, not a claim of held-out generalization.
RULES = [
 ('web sites', 'web development html css javascript'),
 ('sql', 'relational database database design'),
 ('charts', 'data visualization visual presentation'),
 ('predict labels', 'machine learning supervised classification'),
 ('patterns in data', 'machine learning clustering'),
 ('hacking', 'cybersecurity vulnerabilities security attacks'),
 ('operating systems', 'processes memory synchronization concurrency'),
 ('internet', 'networks protocols routing transport'),
 ('phone', 'mobile application android ios'),
 ('software with a team', 'software engineering testing development'),
 ('huge datasets', 'large scale distributed storage'),
 ('multiple computers', 'distributed systems databases'),
]

def query_terms(query, stem, expansion_weight=0):
    counts = Counter(tokenize(query, stem))
    if expansion_weight:
        normalized = query.lower().replace('websites', 'web sites')
        additions = set()
        for phrase, expansion in RULES:
            if phrase in normalized:
                additions.update(tokenize(expansion, stem))
        for word in sorted(additions):
            if word not in counts:
                counts[word] = expansion_weight
    return counts

class BM25:
    def __init__(self, courses, stem):
        self.courses = courses
        self.tokens = [tokenize(c['code']+' '+c['title']+' '+c['description'],stem) for c in courses]
        self.counts = [Counter(tokens) for tokens in self.tokens]
        self.lengths = np.array([len(tokens) for tokens in self.tokens])
        self.average_length = float(self.lengths.mean())
        df = Counter(term for counts in self.counts for term in counts)
        self.idf = {term: math.log(1+(len(courses)-freq+.5)/(freq+.5)) for term,freq in df.items()}
        self.term_scores = {}
        for term in df:
            frequencies=np.array([counts[term] for counts in self.counts],dtype=float)
            denominator=frequencies+1.2*(1-.75+.75*self.lengths/self.average_length)
            self.term_scores[term]=self.idf[term]*frequencies*2.2/denominator

    def rank(self, terms):
        scores=np.zeros(len(self.courses))
        for term,weight in terms.items():
            if term in self.term_scores: scores += weight*self.term_scores[term]
        order=np.argsort(-scores,kind='stable')
        return [(self.courses[int(i)]['id'],float(scores[i])) for i in order if scores[i]>0]


def metrics(ranking, judgments, k=5):
    top=[course for course,score in ranking[:k]]
    grades=[judgments.get(course,0) for course in top]
    dcg=sum((2**grade-1)/math.log2(i+2) for i,grade in enumerate(grades))
    ideal=sorted(judgments.values(),reverse=True)[:k]
    idcg=sum((2**grade-1)/math.log2(i+2) for i,grade in enumerate(ideal))
    return {'P@5':sum(grade>0 for grade in grades)/k,
            'nDCG@5':dcg/idcg if idcg else 0,
            'Judged@5':sum(course in judgments for course in top)/k}


def run():
    courses, excluded=read_courses()
    (SOURCE/'courses.json').write_text(json.dumps(courses,indent=2)+'\n')
    (SOURCE/'excluded_courses.json').write_text(json.dumps(excluded,indent=2)+'\n')
    ids={course['id'] for course in courses}
    judgments={f'Q{i+1:02}':dict(values) for i,values in enumerate(QRELS)}
    missing=sorted({course for vals in QRELS for course,_ in vals}-ids)
    assert not missing, missing
    assert sum(map(len,QRELS))==46
    queries=[{'id':f'Q{i+1:02}','query':q,'narrative':n,'judgments':judgments[f'Q{i+1:02}']} for i,(q,n) in enumerate(QUERIES)]
    (SOURCE/'evaluation.json').write_text(json.dumps(queries,indent=2)+'\n')
    settings=[('BM25_no_stemming',False,0),('BM25',True,0),('Expansion_0.25',True,.25),('Expansion_0.50',True,.5)]
    models={stem:BM25(courses,stem) for stem in [False,True]}
    all_runs={}; rows=[]; summary={}
    for name,stem,weight in settings:
        model=models[stem]; all_runs[name]={}
        for query in queries:
            terms=query_terms(query['query'],stem,weight)
            start=perf_counter(); ranking=model.rank(terms); elapsed=perf_counter()-start
            all_runs[name][query['id']]=ranking
            score=metrics(ranking,query['judgments'])
            restricted=[item for item in ranking if item[0] in query['judgments']]
            restricted_scores=metrics(restricted,query['judgments'])
            rows.append({'method':name,'query_id':query['id'],**score,'query_seconds':elapsed,
                         'candidate_only_P@5':restricted_scores['P@5'],
                         'candidate_only_nDCG@5':restricted_scores['nDCG@5']})
        subset=[r for r in rows if r['method']==name]
        summary[name]={key:float(np.mean([r[key] for r in subset])) for key in subset[0] if key not in ['method','query_id']}
    with (RESULTS/'per_query.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (RESULTS/'rankings.json').write_text(json.dumps(all_runs,indent=2)+'\n')
    pool=[]
    for query in queries:
        pooled=sorted({course for runs in all_runs.values() for course,_ in runs[query['id']][:10]}|set(query['judgments']))
        for course in pooled:
            pool.append({'query_id':query['id'],'query':query['query'],'course_id':course,
                         'existing_grade':query['judgments'].get(course,''),'ariv_grade':'','shivaan_grade':'','resolved_grade':''})
    with (RESULTS/'judgment_pool_for_review.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(pool[0]));writer.writeheader();writer.writerows(pool)
    summary_record={'courses':len(courses),'excluded':len(excluded),'queries':len(queries),'judgments':46,
                    'distinct_judged_courses':len({c for pairs in QRELS for c,_ in pairs}),
                    'departments':dict(Counter(c['id'][:2] for c in courses)),
                    'levels':dict(Counter(c['level'] for c in courses)),
                    'pooled_candidates':len(pool),'methods':summary,
                    'rules':RULES,'query_set_role':'development; no independent holdout',
                    'judgment_basis':'46 submitted preliminary grades; new retrieved courses remain unjudged',
                    'python':platform.python_version(), 'numpy':np.__version__,
                    'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.glob('*.html')}}
    (RESULTS/'summary.json').write_text(json.dumps(summary_record,indent=2)+'\n')
    print(json.dumps(summary_record,indent=2))

if __name__=='__main__': run()
