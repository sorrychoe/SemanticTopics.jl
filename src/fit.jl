# Unit-length Float32 copy of the embeddings, checked against the number of documents.
function normalized(embeddings::AbstractMatrix{<:Real}, ndocs)
    d, n = size(embeddings)
    if n != ndocs
        hint = d == ndocs ? " Documents must be columns; pass permutedims(embeddings)." : ""
        throw(DimensionMismatch("got $ndocs documents but $n embedding columns.$hint / " *
                                "문서는 $(ndocs)개인데 임베딩 열은 $(n)개입니다. 문서 하나가 한 열이어야 합니다."))
    end
    e = Matrix{Float32}(embeddings)
    for (j, c) in enumerate(eachcol(e))
        len = norm(c)
        isfinite(len) && len > 0 ||
            throw(ArgumentError("the embedding of document $j is zero or not finite. / " *
                                "문서 $(j)의 임베딩이 영벡터이거나 유한하지 않습니다."))
        c ./= len
    end
    e
end

"""
    fit(TopicModel, docs, embeddings; k=nothing, min_topic_size=10, min_samples=min_topic_size,
        n_neighbors=15, n_components=5) -> TopicModel

Fit a topic model: reduce the embeddings with UMAP, cluster them, and describe each cluster
by its c-TF-IDF words.

- `docs`: one vector of words per document. `missing` counts as an empty document, and
  `missing` words are skipped.
- `embeddings`: a dimensions × documents matrix from any embedding model. Embed the original
  text, not the words. Matrices from Python usually have documents in rows: use `permutedims`.
- `k`: number of topics. If given, k-means assigns every document to one of `k` topics.
  Otherwise HDBSCAN finds the number of topics and marks unclear documents as outliers
  (topic `0`); see [`reduce_outliers`](@ref).
- `min_topic_size`: smallest number of documents in a topic (HDBSCAN only). Raise it to get
  fewer, broader topics.
- `min_samples`: how conservative HDBSCAN is; lower values leave fewer outliers.
  As in Python's hdbscan, the document itself is not counted.
- `n_neighbors`, `n_components`: UMAP neighborhood size and output dimensions.

Results vary between runs; call `Random.seed!` first to reproduce them. HDBSCAN's running time
grows with the square of the number of documents, so prefer `k` for very large corpora.
"""
function StatsAPI.fit(::Type{TopicModel}, docs, embeddings::AbstractMatrix{<:Real}; k::Union{Nothing,Integer}=nothing,
                      min_topic_size::Integer=10, min_samples::Integer=min_topic_size,
                      n_neighbors::Integer=15, n_components::Integer=5)
    vocab, dtm = document_term_matrix(docs)
    e = normalized(embeddings, length(docs))
    n = length(docs)
    n_neighbors >= 2 && n_components >= 1 ||
        throw(ArgumentError("n_neighbors must be at least 2 and n_components at least 1."))
    n > max(n_neighbors, n_components + 1) ||
        throw(ArgumentError("$n documents are too few for n_neighbors=$n_neighbors, n_components=$n_components. / " *
                            "문서 $(n)개는 너무 적습니다."))
    if k === nothing
        2 <= min_topic_size < n ||
            throw(ArgumentError("min_topic_size must be between 2 and $(n - 1)."))
        1 <= min_samples < n || throw(ArgumentError("min_samples must be between 1 and $(n - 1)."))
    else
        1 <= k <= n || throw(ArgumentError("k must be between 1 and $n."))
    end
    # UMAP.jl rejects BERTopic's min_dist = 0; 1e-6 gives the same curve. Epochs follow umap-learn.
    x = UMAP.fit(e, Int(n_components); n_neighbors=Int(n_neighbors), metric=CosineDist(), min_dist=1e-6,
                 n_epochs=n <= 10_000 ? 500 : 200).embedding
    labels = if k === nothing
        density_clusters(x, min_topic_size, min_samples)
    else
        Clustering.assignments(Clustering.kmeans(x, k))
    end
    TopicModel(vocab, dtm, e, labels)
end

# HDBSCAN labels of the columns of `x`, 0 for noise. HDBSCAN.jl counts a point as its own first
# neighbor and Python's hdbscan (used by BERTopic) does not, hence the + 1.
# ponytail: HDBSCAN.jl is O(n²) (80,000 documents take about a minute); needs a tree-based MST
# upstream if that becomes a problem.
function density_clusters(x, min_topic_size, min_samples)
    h = HDBSCAN.Hdbscan(Int(min_topic_size), Int(min_samples) + 1; copy=true)
    HDBSCAN.labels(HDBSCAN.fit!(h, permutedims(x))) .+ 1  # noise is -1
end
