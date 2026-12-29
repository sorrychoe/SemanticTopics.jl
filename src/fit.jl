# Unit-length Float32 copy of the embeddings, checked against the number of documents.
# 문서 수와 맞는지 확인하고 길이 1로 정규화한 Float32 사본을 만든다.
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

- `docs`: one vector of words per document. `missing` counts as an empty document.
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

임베딩을 UMAP으로 축소해 군집화하고, 군집마다 c-TF-IDF로 대표 단어를 뽑아 토픽모델을 만든다.

- `docs`: 문서별 단어 벡터. `missing`은 빈 문서로 본다.
- `embeddings`: 차원 × 문서 행렬. 어떤 임베딩 모델이든 좋다. 단어가 아니라 원문을 임베딩한다.
  Python에서 만든 행렬은 대개 문서가 행이므로 `permutedims`로 바꾼다.
- `k`: 토픽 수. 주면 k-means로 모든 문서를 `k`개 토픽에 배정한다. 생략하면 HDBSCAN이 토픽 수를
  정하고 애매한 문서는 이상치(토픽 `0`)로 둔다. [`reduce_outliers`](@ref) 참고.
- `min_topic_size`: 토픽의 최소 문서 수(HDBSCAN 전용). 키우면 토픽이 적고 넓어진다.
- `min_samples`: HDBSCAN의 보수적인 정도. 낮추면 이상치가 줄어든다.
  Python hdbscan처럼 문서 자신은 세지 않는다.
- `n_neighbors`, `n_components`: UMAP의 이웃 수와 출력 차원.

실행마다 결과가 달라지므로 재현하려면 먼저 `Random.seed!`를 부른다. HDBSCAN의 실행 시간은 문서 수의
제곱에 비례하므로 문서가 아주 많으면 `k`를 쓰는 편이 낫다.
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
        min_topic_size >= 2 && 1 <= min_samples < n ||
            throw(ArgumentError("min_topic_size must be at least 2 and min_samples between 1 and $(n - 1)."))
    else
        1 <= k <= n || throw(ArgumentError("k must be between 1 and $n."))
    end
    # UMAP.jl rejects BERTopic's min_dist = 0; 1e-6 gives the same curve. Epochs follow umap-learn.
    # UMAP.jl은 BERTopic의 min_dist = 0을 받지 않는다. 1e-6이면 곡선이 같다. 에폭 수는 umap-learn을 따른다.
    x = UMAP.fit(e, n_components; n_neighbors, metric=CosineDist(), min_dist=1e-6,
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
# `x`의 열을 HDBSCAN으로 군집화한 레이블. 잡음은 0이다. HDBSCAN.jl은 자기 자신도 이웃으로 세지만
# BERTopic이 쓰는 Python hdbscan은 세지 않으므로 1을 더한다.
# ponytail: HDBSCAN.jl is O(n²) (80,000 documents take about a minute); needs a tree-based MST
# upstream if that becomes a problem.
# HDBSCAN.jl은 O(n²)이다(8만 건에 약 1분). 문제가 되면 트리 기반 MST가 필요하다.
function density_clusters(x, min_topic_size, min_samples)
    h = HDBSCAN.Hdbscan(Int(min_topic_size), Int(min_samples) + 1; copy=true)
    HDBSCAN.labels(HDBSCAN.fit!(h, permutedims(x))) .+ 1  # noise is -1 / 잡음은 -1
end
