# SemanticTopics.jl

[한국어](README.ko.md) | English

Topic modeling with document embeddings for Julia, in pure Julia. It follows [BERTopic](https://github.com/MaartenGr/BERTopic) (Grootendorst, 2022): reduce the embeddings with UMAP, cluster them with HDBSCAN or k-means, and describe each cluster by its c-TF-IDF words.

You bring the words and the embeddings, so any tokenizer and any embedding model works. This package is not affiliated with BERTopic.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/sorrychoe/SemanticTopics.jl")
```

Requires Julia 1.10 or later.

## Usage

`fit` takes one vector of words per document and a matrix with **one column per document**.

```julia
using SemanticTopics, Random

Random.seed!(1)                          # results vary between runs
m = fit(TopicModel, docs, embeddings)    # TopicModel(131 topics, 9107 documents, 3878 outliers)

topicinfo(m)               # (topic, size, words) columns, ready for DataFrame(...)
topwords(m, 1)             # ["word" => weight, ...]
topics(m)                  # topic of each document, 0 = outlier
representative_docs(m, 1)  # numbers of the most typical documents
```

Topics are numbered from the largest. Functions that change topics return a new model.

### Embeddings

Embed the original text, not the words. For example, in Python:

```python
from sentence_transformers import SentenceTransformer
import numpy as np
np.save("embeddings.npy", SentenceTransformer("jhgan/ko-sroberta-multitask").encode(texts))
```

Python puts documents in rows, so transpose the matrix in Julia:

```julia
using NPZ
embeddings = permutedims(npzread("embeddings.npy"))
```

### Korean text

Use nouns from [KiwiKorean.jl](https://github.com/sorrychoe/KiwiKorean.jl) as the words, so that particles do not split one word into many:

```julia
using KiwiKorean
docs = nouns.(texts)
```

### Number of topics and outliers

| Goal | How |
|---|---|
| Fewer, broader topics | raise `min_topic_size` (default 10) |
| A fixed number of topics, no outliers | `fit(TopicModel, docs, embeddings; k=20)` (k-means) |
| Fewer outliers | lower `min_samples`, or `reduce_outliers(m; threshold=0.3)` |
| Join similar topics | `merge_topics(m, [2, 5])` or `merge_topics(m, [[2, 5], [1, 7]])` |

HDBSCAN often leaves many outliers: 42% of 9,107 Korean headlines with the defaults, and 21% with `min_topic_size=50`. Assigning them all makes topics less pure (0.76 to 0.71 in the latter case), so consider a `threshold`.

### Topics over time

Round the dates to the period you want:

```julia
using DataFrames, Dates
trend = DataFrame(topics_over_time(m, floor.(dates, Month)))   # time, topic, count, share, words
```

## Comparison with Python

Both sides get the same embeddings and the same words. Values are means of 5 seeds.

### English: 20 Newsgroups

The data set used in BERTopic's documentation and paper: all 18,846 posts without headers, footers and quotes, embedded with `all-MiniLM-L6-v2`, English stop words removed. The Python side is BERTopic 0.17.4.

| | BERTopic, `min_topic_size=10` | SemanticTopics, `10` | BERTopic, `50` | SemanticTopics, `50` |
|---|---|---|---|---|
| Topics (± SD) | 214 ± 8 | 242 ± 15 | 27 ± 8 | 30 ± 10 |
| Outliers | 35.0% | 37.3% | 18.3% | 20.9% |
| Cluster purity | 0.670 | 0.699 | 0.500 | 0.502 |
| NMI with the 20 newsgroups | 0.555 | 0.552 | 0.583 | 0.585 |
| Topic coherence (NPMI) | 0.231 | 0.233 | 0.301 | 0.302 |
| Topic diversity | 0.822 | 0.812 | 0.878 | 0.881 |

Purity and NMI leave outliers out. NPMI is computed from the top 10 words and their co-occurrence within documents, so it is not comparable with the paper's figures.

Quality is about the same, but with the default size SemanticTopics finds somewhat more topics (13% here). With `min_topic_size=50` the number of topics depends strongly on the seed in both: 20 to 41 in SemanticTopics.

### Korean: news headlines

On 9,107 Korean news headlines ([KLUE-YNAT](https://huggingface.co/datasets/klue/klue)) embedded with `ko-sroberta-multitask`, with BERTopic's default UMAP and HDBSCAN settings:

| | umap-learn + hdbscan | UMAP.jl + HDBSCAN.jl |
|---|---|---|
| Topics | 120 | 118 |
| Outliers | 41.7% | 42.5% |
| Cluster purity | 0.817 | 0.817 |
| NMI with the true sections | 0.387 | 0.392 |

For the same clusters, c-TF-IDF weights agree with BERTopic's within 0.1% on both data sets.

HDBSCAN.jl takes time proportional to the square of the number of documents: about 3 s for 20,000, 14 s for 40,000 and 51 s for 80,000. Use `k` for larger corpora.

## Not included

Computing embeddings, assigning new documents to a fitted model, automatic topic reduction and plotting.

## Reference

> Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. <https://arxiv.org/abs/2203.05794>

## License

MIT (see [LICENSE](LICENSE)).
