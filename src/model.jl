"""
    TopicModel

A fitted topic model; create one with [`fit`](@ref). Topics are numbered `1:ntopics(m)` from
the largest to the smallest, and `0` marks outliers. Functions that change topics, such as
[`merge_topics`](@ref), return a new model and leave the original as it is.

적합된 토픽모델. [`fit`](@ref)으로 만든다. 토픽 번호는 큰 토픽부터 `1:ntopics(m)`이고 `0`은
이상치다. [`merge_topics`](@ref)처럼 토픽을 바꾸는 함수는 새 모델을 돌려주고 원본은 그대로 둔다.
"""
struct TopicModel
    vocab::Vector{String}
    dtm::SparseMatrixCSC{Int,Int}          # words × documents / 단어 × 문서
    embeddings::Matrix{Float32}            # dimensions × documents / 차원 × 문서
    topics::Vector{Int}
    ntopics::Int
    idf::Vector{Float64}
    weights::SparseMatrixCSC{Float64,Int}  # words × topics, c-TF-IDF / 단어 × 토픽
    function TopicModel(vocab, dtm, embeddings, labels)
        z, k = number_topics(labels)
        counts = class_counts(dtm, z, k)
        # Outliers form a class of their own here, as in BERTopic, so words that are common
        # among them count as common.
        # BERTopic처럼 이상치도 하나의 클래스로 센다. 이상치에 흔한 단어도 흔한 단어로 취급된다.
        nclasses = k + (0 in z)
        idf = log.(1 .+ (sum(dtm) / nclasses) ./ vec(sum(dtm; dims=2)))
        new(vocab, dtm, embeddings, z, k, idf, ctfidf(counts, idf))
    end
end

# Renumber labels by topic size; labels below 1 become 0 (outliers).
# 토픽 크기순으로 번호를 다시 매긴다. 1보다 작은 레이블은 0(이상치)이 된다.
function number_topics(labels)
    sizes = Dict{Int,Int}()
    for l in labels
        l > 0 && (sizes[l] = get(sizes, l, 0) + 1)
    end
    order = sort!(collect(keys(sizes)); by=l -> (-sizes[l], l))
    new = Dict(l => i for (i, l) in enumerate(order))
    [get(new, l, 0) for l in labels], length(order)
end

# Word counts per topic (words × topics) / 토픽별 단어 빈도
function class_counts(dtm, z, k)
    d = findall(>(0), z)
    dtm * sparse(d, z[d], 1, length(z), k)
end

# Class-based TF-IDF (Grootendorst, 2022): tf within the topic × log(1 + A / f), where f is the
# word's total frequency and A the mean number of words per class.
# 클래스 기반 TF-IDF: 토픽 안 상대빈도 × log(1 + A / f). f는 단어의 전체 빈도, A는 클래스당 평균 단어 수.
function ctfidf(counts, idf)
    w = float(counts)
    for k in axes(w, 2)
        r = nzrange(w, k)
        n = sum(@view nonzeros(w)[r])
        for i in r
            nonzeros(w)[i] *= idf[rowvals(w)[i]] / n
        end
    end
    w
end

# `missing` documents are treated as empty, so the output of broadcasting a tokenizer over a
# column with gaps can be used directly.
# `missing` 문서는 빈 문서로 본다. 결측이 있는 열을 토큰화한 결과를 그대로 넣을 수 있다.
words(doc) = doc
words(::Missing) = ()
words(::AbstractString) =
    throw(ArgumentError("documents must be tokenized: pass a vector of words for each document, " *
                        "not a string. / 문서는 문자열이 아니라 단어 벡터로 넣어야 합니다."))

function document_term_matrix(docs)
    vocab = sort!(unique(String(w) for d in docs for w in words(d)))
    index = Dict(w => i for (i, w) in enumerate(vocab))
    I, J = Int[], Int[]
    for (j, d) in enumerate(docs), w in words(d)
        push!(I, index[w])
        push!(J, j)
    end
    vocab, sparse(I, J, 1, length(vocab), length(docs))
end

function topcolumn(m::TopicModel, weights, k, n)
    r = nzrange(weights, k)
    v, x = rowvals(weights)[r], nonzeros(weights)[r]
    o = partialsortperm(x, 1:min(n, length(x)); rev=true)
    [m.vocab[v[i]] => x[i] for i in o]
end

check_topic(m, k) = 1 <= k <= m.ntopics ||
    throw(ArgumentError("no topic $k; the model has topics 1 to $(m.ntopics). / 토픽 $(k)이 없습니다."))

"""
    topics(m) -> Vector{Int}

Topic of each document, `0` for outliers. / 문서별 토픽 번호. 이상치는 `0`이다.
"""
topics(m::TopicModel) = m.topics

"""
    ntopics(m) -> Int

Number of topics, not counting outliers. / 이상치를 뺀 토픽 수.
"""
ntopics(m::TopicModel) = m.ntopics

"""
    topwords(m, k; n=10) -> Vector{Pair{String,Float64}}
    topwords(m; n=10)

The `n` words with the highest c-TF-IDF weight in topic `k`, or in every topic, as
`word => weight` pairs.

토픽 `k`(생략하면 모든 토픽)에서 c-TF-IDF 가중치가 가장 큰 단어 `n`개를 `단어 => 가중치`로 돌려준다.
"""
function topwords(m::TopicModel, k::Integer; n::Integer=10)
    check_topic(m, k)
    topcolumn(m, m.weights, k, n)
end
topwords(m::TopicModel; n::Integer=10) = [topwords(m, k; n) for k in 1:m.ntopics]

"""
    topicinfo(m; n=10) -> NamedTuple

Columns `(topic, size, words)` with one row per topic, ready for `DataFrame(...)`. If there
are outliers, they are the last row, as topic `0` without words.

토픽마다 한 행인 `(topic, size, words)` 열 묶음. `DataFrame(...)`으로 바로 바꿀 수 있다.
이상치가 있으면 마지막 행에 단어 없는 토픽 `0`으로 들어간다.
"""
function topicinfo(m::TopicModel; n::Integer=10)
    topic = collect(1:m.ntopics)
    words = [first.(topwords(m, k; n)) for k in topic]
    if 0 in m.topics
        push!(topic, 0)
        push!(words, String[])
    end
    (; topic, size=[count(==(k), m.topics) for k in topic], words)
end

Base.show(io::IO, m::TopicModel) =
    print(io, "TopicModel(", m.ntopics, " topics, ", length(m.topics), " documents, ", count(==(0), m.topics), " outliers)")
