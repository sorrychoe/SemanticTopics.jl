"""
    TopicModel

A fitted topic model; create one with [`fit`](@ref). Topics are numbered `1:ntopics(m)` from
the largest to the smallest, and `0` marks outliers. Functions that change topics, such as
[`merge_topics`](@ref), return a new model and leave the original as it is.
"""
struct TopicModel
    vocab::Vector{String}
    dtm::SparseMatrixCSC{Int,Int}          # words × documents
    embeddings::Matrix{Float32}            # dimensions × documents
    topics::Vector{Int}
    ntopics::Int
    idf::Vector{Float64}
    weights::SparseMatrixCSC{Float64,Int}  # words × topics, c-TF-IDF
    function TopicModel(vocab, dtm, embeddings, labels)
        z, k = number_topics(labels)
        counts = class_counts(dtm, z, k)
        # Outliers form a class of their own here, as in BERTopic, so words that are common
        # among them count as common.
        nclasses = k + (0 in z)
        idf = log.(1 .+ (sum(dtm) / nclasses) ./ vec(sum(dtm; dims=2)))
        new(vocab, dtm, embeddings, z, k, idf, ctfidf(counts, idf))
    end
end

# Renumber labels by topic size; labels below 1 become 0 (outliers).
function number_topics(labels)
    sizes = Dict{Int,Int}()
    for l in labels
        l > 0 && (sizes[l] = get(sizes, l, 0) + 1)
    end
    order = sort!(collect(keys(sizes)); by=l -> (-sizes[l], l))
    new = Dict(l => i for (i, l) in enumerate(order))
    [get(new, l, 0) for l in labels], length(order)
end

# Word counts per topic (words × topics)
function class_counts(dtm, z, k)
    d = findall(>(0), z)
    dtm * sparse(d, z[d], 1, length(z), k)
end

# Class-based TF-IDF (Grootendorst, 2022): tf within the topic × log(1 + A / f), where f is the
# word's total frequency and A the mean number of words per class.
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

# `missing` documents are treated as empty and `missing` words are skipped, so the output of
# broadcasting a tokenizer over a column with gaps can be used directly.
words(doc) = (String(w) for w in skipmissing(doc))
words(::Missing) = ()
words(::AbstractString) =
    throw(ArgumentError("documents must be tokenized: pass a vector of words for each document, " *
                        "not a string. / 문서는 문자열이 아니라 단어 벡터로 넣어야 합니다."))

function document_term_matrix(docs)
    vocab = sort!(unique(w for d in docs for w in words(d)))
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

Topic of each document, `0` for outliers.
"""
topics(m::TopicModel) = copy(m.topics)

"""
    ntopics(m) -> Int

Number of topics, not counting outliers.
"""
ntopics(m::TopicModel) = m.ntopics

"""
    topwords(m, k; n=10) -> Vector{Pair{String,Float64}}
    topwords(m; n=10)

The `n` words with the highest c-TF-IDF weight in topic `k`, or in every topic, as
`word => weight` pairs.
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
