"""
    SemanticTopics

Topic modeling with document embeddings: UMAP, HDBSCAN (or k-means) and c-TF-IDF, after
[BERTopic](https://arxiv.org/abs/2203.05794).

문서 임베딩 기반 토픽모델링 패키지. [BERTopic](https://arxiv.org/abs/2203.05794)의 방식대로
UMAP, HDBSCAN(또는 k-means), c-TF-IDF를 차례로 적용한다.
"""
module SemanticTopics

using Clustering: Clustering
using Distances: CosineDist
using HDBSCAN: HDBSCAN
using LinearAlgebra
using SparseArrays
using StatsAPI: StatsAPI, fit
using UMAP: UMAP

export TopicModel, fit, topics, ntopics, topwords, topicinfo,
       representative_docs, reduce_outliers, merge_topics, topics_over_time

include("model.jl")     # model type, c-TF-IDF and topic words / 모델 타입, c-TF-IDF, 토픽 단어
include("fit.jl")       # UMAP + HDBSCAN or k-means / UMAP + HDBSCAN 또는 k-means
include("refine.jl")    # representative documents, outliers, merging / 대표 문서, 이상치 재배정, 병합
include("time.jl")      # topics per period / 기간별 토픽

end # module
