# Word2Vec (Skip-Gram vs CBOW) on the BBC News Corpus

This repository contains NLP Assignment 1 for the BITS Pilani WILP M.Tech. AIML programme (Natural Language Processing, AIMLCZG530). It was submitted by Group 136: Hamza Aziz, Ashutosh Bhayde, Shalabh Vilas Khanzode, Gracy Winifred Menezes and Harikumar T.

The project trains static word embeddings on [BBC Full Text Document Classification](https://www.kaggle.com/datasets/alfathterry/bbc-full-text-document-classification): 2,225 articles in 5 topics, of which 2,126 remain after removing duplicates. It uses gensim Word2Vec with **Skip-Gram and CBOW at context windows 2, 5 and 10**, and studies how the architecture and the window size change what the vectors encode.

## Contents

| File | What it is |
|------|------------|
| `NLP_Assignment1_Group136.ipynb` | The executed notebook: theory with worked numerical examples, code and an observation/inference section for every question |
| `NLP_Assignment1_Group136.pdf` | A PDF export of the notebook, including all outputs |
| `requirements.txt` | The package versions used |

## Questions covered

1. Load the dataset as a DataFrame and remove exact duplicates.
2. Clean the text: lowercase it, fix the mangled `£` (stored as `xc2xa3`), and remove punctuation, digits, NLTK stopwords and 1-character tokens.
3. Build `X`/`y` and train 6 Word2Vec models (Skip-Gram and CBOW × windows 2, 5 and 10). Each article is turned into a document vector by averaging its word vectors.
4. Compare static and contextual embeddings, illustrated with "apple": every model learned only the company sense.
5. Find the nearest neighbours of `economy` across the six models, with Jaccard overlap and per-model PCA.
6. Show the full 100-d embeddings of the most frequent word (`said`).
7. Outline how to build domain-specific embeddings for bioinformatics.

## Key findings

- **Window size:** with w=2, the neighbours of `economy` are substitutes and related word forms (`economies`, `recovery`, `exports`). With w=10 they become topical (`unemployment`, `recession`, `forecast`). The top-10 neighbour sets for Skip-Gram at w=2 and w=10 share almost nothing (Jaccard 0.05).
- **Architecture:** training time for Skip-Gram grows about 5× from w=2 to w=10, while CBOW's grows about 1.6×. CBOW's absolute cosine scores are higher, but they are not comparable across models; only the rankings are.
- **Static-embedding limits:** "apple" gets a single vector, which captures only the company sense. `said` has broad contexts, so its vector reflects a reporting-verb role rather than a topic.

## Run

```bash
pip install -r requirements.txt
PYTHONHASHSEED=42 jupyter notebook NLP_Assignment1_Group136.ipynb
```

On first run the notebook downloads the dataset with `kagglehub` into `data/`, which is git-ignored. Training is single-threaded with a fixed seed so results can be reproduced. Expect about 4 minutes on a CPU.
