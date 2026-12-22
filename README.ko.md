# SemanticTopics.jl

한국어 | [English](README.md)

문서 임베딩으로 토픽모델링을 하는 순수 Julia 패키지입니다. [BERTopic](https://github.com/MaartenGr/BERTopic)(Grootendorst, 2022)의 방식대로 임베딩을 UMAP으로 축소하고, HDBSCAN 또는 k-means로 군집화한 뒤, 군집마다 c-TF-IDF로 대표 단어를 뽑습니다.

단어와 임베딩은 직접 넣으므로 어떤 토크나이저와 임베딩 모델이든 쓸 수 있습니다. BERTopic의 공식 패키지가 아닙니다.

## 설치

```julia
using Pkg
Pkg.add(url="https://github.com/sorrychoe/SemanticTopics.jl")
```

Julia 1.10 이상이 필요합니다.

## 사용법

`fit`에는 문서별 단어 벡터와, **문서 하나가 한 열**인 행렬을 넣습니다.

```julia
using SemanticTopics, Random

Random.seed!(1)                          # 실행마다 결과가 달라진다
m = fit(TopicModel, docs, embeddings)    # TopicModel(131 topics, 9107 documents, 3878 outliers)

topicinfo(m)               # (topic, size, words) 열. DataFrame(...)으로 바로 변환
topwords(m, 1)             # ["단어" => 가중치, ...]
topics(m)                  # 문서별 토픽 번호. 0은 이상치
representative_docs(m, 1)  # 가장 전형적인 문서의 번호
```

토픽 번호는 큰 토픽부터 매깁니다. 토픽을 바꾸는 함수는 새 모델을 돌려줍니다.

### 임베딩

단어가 아니라 원문을 임베딩합니다. 예를 들어 Python에서는 다음과 같습니다.

```python
from sentence_transformers import SentenceTransformer
import numpy as np
np.save("embeddings.npy", SentenceTransformer("jhgan/ko-sroberta-multitask").encode(texts))
```

Python에서는 문서가 행이므로 Julia에서 전치합니다.

```julia
using NPZ
embeddings = permutedims(npzread("embeddings.npy"))
```

### 한국어 텍스트

[KiwiKorean.jl](https://github.com/sorrychoe/KiwiKorean.jl)로 뽑은 명사를 단어로 쓰면, 조사 때문에 같은 단어가 여러 개로 갈라지지 않습니다.

```julia
using KiwiKorean
docs = nouns.(texts)
```

### 토픽 수와 이상치

| 목적 | 방법 |
|---|---|
| 토픽을 적고 넓게 | `min_topic_size`를 키운다(기본값 10) |
| 토픽 수를 고정하고 이상치를 없앤다 | `fit(TopicModel, docs, embeddings; k=20)` (k-means) |
| 이상치를 줄인다 | `min_samples`를 낮추거나 `reduce_outliers(m; threshold=0.3)` |
| 비슷한 토픽을 합친다 | `merge_topics(m, [2, 5])` 또는 `merge_topics(m, [[2, 5], [1, 7]])` |

HDBSCAN은 이상치를 많이 남기는 편입니다. 한국어 뉴스 제목 9,107건에서 기본값으로는 42%, `min_topic_size=50`으로는 21%였습니다. 모두 배정하면 토픽의 순도가 떨어지므로(뒤의 경우 0.76에서 0.71로) `threshold`를 함께 쓰는 것이 좋습니다.

### 시간별 추이

날짜를 원하는 단위로 묶어서 넣습니다.

```julia
using DataFrames, Dates
trend = DataFrame(topics_over_time(m, floor.(dates, Month)))   # time, topic, count, share, words
```

## Python과 비교

양쪽에 같은 임베딩과 같은 단어를 넣었습니다. 값은 시드 5개의 평균입니다.

### 영어: 20 Newsgroups

BERTopic의 공식 문서와 논문에서 쓰는 데이터입니다. 머리말, 꼬리말, 인용을 뺀 게시글 18,846건 전체를 `all-MiniLM-L6-v2`로 임베딩하고 영어 불용어를 제거했습니다. Python 쪽은 BERTopic 0.17.4입니다.

| | BERTopic, `min_topic_size=10` | SemanticTopics, `10` | BERTopic, `50` | SemanticTopics, `50` |
|---|---|---|---|---|
| 토픽 수 (± 표준편차) | 214 ± 8 | 242 ± 15 | 27 ± 8 | 30 ± 10 |
| 이상치 | 35.0% | 37.3% | 18.3% | 20.9% |
| 군집 순도 | 0.670 | 0.699 | 0.500 | 0.502 |
| 뉴스그룹 20개와의 NMI | 0.555 | 0.552 | 0.583 | 0.585 |
| 토픽 일관성(NPMI) | 0.231 | 0.233 | 0.301 | 0.302 |
| 토픽 다양성 | 0.822 | 0.812 | 0.878 | 0.881 |

순도와 NMI는 이상치를 빼고 계산했습니다. NPMI는 상위 단어 10개가 같은 문서에 함께 나오는 빈도로 계산했으므로 논문의 수치와 직접 비교할 수 없습니다.

품질은 비슷하지만, 기본 크기에서는 SemanticTopics가 토픽을 조금 더 많이 찾습니다(여기서는 13%). `min_topic_size=50`에서는 양쪽 모두 토픽 수가 시드에 따라 크게 달라집니다(SemanticTopics는 20~41개).

### 한국어: 뉴스 제목

한국어 뉴스 제목 9,107건([KLUE-YNAT](https://huggingface.co/datasets/klue/klue))을 `ko-sroberta-multitask`로 임베딩하고, BERTopic의 기본 UMAP·HDBSCAN 설정으로 비교했습니다.

| | umap-learn + hdbscan | UMAP.jl + HDBSCAN.jl |
|---|---|---|
| 토픽 수 | 120 | 118 |
| 이상치 | 41.7% | 42.5% |
| 군집 순도 | 0.817 | 0.817 |
| 실제 분류와의 NMI | 0.387 | 0.392 |

같은 군집이면 c-TF-IDF 가중치는 BERTopic과 두 데이터 모두에서 0.1% 이내로 일치합니다.

HDBSCAN.jl의 실행 시간은 문서 수의 제곱에 비례합니다. 2만 건에 약 3초, 4만 건에 14초, 8만 건에 51초가 걸립니다. 더 큰 말뭉치에는 `k`를 쓰세요.

## 포함하지 않는 기능

임베딩 계산, 적합된 모델에 새 문서 배정, 토픽 수 자동 축소, 시각화.

## 참고문헌

> Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. <https://arxiv.org/abs/2203.05794>

## 라이선스

MIT ([LICENSE](LICENSE) 참고).
