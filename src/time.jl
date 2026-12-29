"""
    topics_over_time(m, times; n=5) -> NamedTuple

Topic sizes and words per period. `times` gives the period of each document as any sortable
value; round dates to the period you want first, e.g. `floor.(dates, Month)`. Documents whose
time is `missing` are left out.

Returns columns `(time, topic, count, share, words)`, one row for every period and topic, ready
for `DataFrame(...)`. `share` is relative to all documents of the period, outliers included, and
`words` are the topic's `n` top words within the period.
"""
function topics_over_time(m::TopicModel, times::AbstractVector; n::Integer=5)
    length(times) == length(m.topics) ||
        throw(DimensionMismatch("got $(length(times)) times for $(length(m.topics)) documents. / " *
                                "문서는 $(length(m.topics))개인데 시간은 $(length(times))개입니다."))
    periods = sort!(unique(skipmissing(times)))
    docs = Dict(p => Int[] for p in periods)
    for (j, t) in enumerate(times)
        ismissing(t) || push!(docs[t], j)
    end
    out = (; time=similar(periods, 0), topic=Int[], count=Int[], share=Float64[], words=Vector{String}[])
    for p in periods
        z = m.topics[docs[p]]
        w = ctfidf(class_counts(m.dtm[:, docs[p]], z, m.ntopics), m.idf)
        for k in 1:m.ntopics
            c = count(==(k), z)
            push!(out.time, p)
            push!(out.topic, k)
            push!(out.count, c)
            push!(out.share, c / length(z))
            push!(out.words, first.(topcolumn(m, w, k, n)))
        end
    end
    out
end
