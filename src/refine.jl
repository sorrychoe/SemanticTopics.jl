# Unit vector at the center of each topic, or zero if the topic's embeddings cancel out
function topic_centers(m::TopicModel)
    c = zeros(Float32, size(m.embeddings, 1), m.ntopics)
    for (j, k) in enumerate(m.topics)
        k > 0 && (c[:, k] .+= @view m.embeddings[:, j])
    end
    foreach(v -> iszero(v) || normalize!(v), eachcol(c))
    c
end

relabel(m::TopicModel, labels) = TopicModel(m.vocab, m.dtm, m.embeddings, labels)

"""
    representative_docs(m, k; n=3) -> Vector{Int}

Numbers of the `n` documents of topic `k` whose embeddings are closest to the topic's center,
closest first.
"""
function representative_docs(m::TopicModel, k::Integer; n::Integer=3)
    check_topic(m, k)
    d = findall(==(k), m.topics)
    s = m.embeddings[:, d]' * topic_centers(m)[:, k]
    d[partialsortperm(s, 1:min(n, length(d)); rev=true)]
end

"""
    reduce_outliers(m; threshold=0) -> TopicModel

Assign each outlier to the topic whose center is most similar to its embedding, if the cosine
similarity is at least `threshold`. Other outliers stay in topic `0`. Topic words are
recomputed and topics renumbered by size.
"""
function reduce_outliers(m::TopicModel; threshold::Real=0)
    m.ntopics > 0 || throw(ArgumentError("the model has no topics. / 모델에 토픽이 없습니다."))
    labels = copy(m.topics)
    out = findall(==(0), labels)
    s = topic_centers(m)' * m.embeddings[:, out]
    for (j, c) in zip(out, eachcol(s))
        best, k = findmax(c)
        best >= threshold && (labels[j] = k)
    end
    relabel(m, labels)
end

"""
    merge_topics(m, ks) -> TopicModel
    merge_topics(m, groups) -> TopicModel

Merge the topics `ks`, e.g. `[2, 5]`, into one, or do so for several groups at once, e.g.
`[[2, 5], [1, 7, 8]]`. Topic words are recomputed and topics renumbered by size, so give all
groups in one call rather than merging one after another.
"""
function merge_topics(m::TopicModel, ks::AbstractVector)
    groups = all(k -> k isa Integer, ks) ? [ks] : ks
    all(g -> g isa AbstractVector && all(k -> k isa Integer, g), groups) ||
        throw(ArgumentError("give topic numbers, e.g. [2, 5], or groups of them, e.g. [[2, 5], [1, 7]]. / " *
                            "토픽 번호나 그 묶음을 넣어야 합니다."))
    merged = reduce(vcat, groups; init=Int[])
    foreach(k -> check_topic(m, k), merged)
    allunique(merged) || throw(ArgumentError("a topic is listed more than once. / 토픽이 두 번 이상 나옵니다."))
    target = collect(1:m.ntopics)
    for g in groups
        isempty(g) || (target[Int.(g)] .= first(g))
    end
    relabel(m, [k == 0 ? 0 : target[k] for k in m.topics])
end
