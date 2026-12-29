"""
    SemanticTopics

Topic modeling with document embeddings: UMAP, HDBSCAN (or k-means) and c-TF-IDF, after
[BERTopic](https://arxiv.org/abs/2203.05794).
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

include("model.jl")     # model type, c-TF-IDF and topic words
include("fit.jl")       # UMAP + HDBSCAN or k-means
include("refine.jl")    # representative documents, outliers, merging
include("time.jl")      # topics per period

end # module
