# Unit vector at the center of each topic / 토픽별 중심 방향의 단위벡터
function topic_centers(m::TopicModel)
    c = zeros(Float32, size(m.embeddings, 1), m.ntopics)
    for (j, k) in enumerate(m.topics)
        k > 0 && (c[:, k] .+= @view m.embeddings[:, j])
    end
    foreach(normalize!, eachcol(c))
    c
end

relabel(m::TopicModel, labels) = TopicModel(m.vocab, m.dtm, m.embeddings, labels)

"""
    representative_docs(m, k; n=3) -> Vector{Int}

Numbers of the `n` documents of topic `k` whose embeddings are closest to the topic's center,
closest first.

토픽 `k`의 문서 중 임베딩이 토픽 중심에 가장 가까운 `n`개의 번호를 가까운 순으로 돌려준다.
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

이상치를 임베딩이 가장 비슷한 토픽에 배정한다. 코사인 유사도가 `threshold`보다 작으면 이상치로
남긴다. 토픽 단어를 다시 계산하고 토픽 번호를 크기순으로 다시 매긴다.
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

토픽 `ks`(예: `[2, 5]`)를 하나로 합친다. `[[2, 5], [1, 7, 8]]`처럼 여러 묶음도 한 번에 합칠 수 있다.
합치면 토픽 번호가 크기순으로 다시 매겨지므로, 여러 묶음은 나누지 말고 한 번에 넘긴다.
"""
function merge_topics(m::TopicModel, groups::AbstractVector{<:AbstractVector{<:Integer}})
    ks = reduce(vcat, groups; init=Int[])
    foreach(k -> check_topic(m, k), ks)
    allunique(ks) || throw(ArgumentError("a topic is listed more than once. / 토픽이 두 번 이상 나옵니다."))
    target = collect(1:m.ntopics)
    for g in groups
        isempty(g) || (target[g] .= first(g))
    end
    relabel(m, [k == 0 ? 0 : target[k] for k in m.topics])
end
merge_topics(m::TopicModel, ks::AbstractVector{<:Integer}) = merge_topics(m, [ks])
