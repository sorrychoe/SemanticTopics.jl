"""
    topics_over_time(m, times; n=5) -> NamedTuple

Topic sizes and words per period. `times` gives the period of each document as any sortable
value; round dates to the period you want first, e.g. `floor.(dates, Month)`. Documents whose
time is `missing` are left out.

Returns columns `(time, topic, count, share, words)`, one row for every period and topic, ready
for `DataFrame(...)`. `share` is relative to all documents of the period, outliers included, and
`words` are the topic's `n` top words within the period.

기간별 토픽 크기와 단어. `times`는 문서별 기간으로, 정렬할 수 있는 값이면 된다. 날짜는
`floor.(dates, Month)`처럼 원하는 단위로 먼저 묶는다. 시간이 `missing`인 문서는 제외한다.

기간과 토픽의 조합마다 한 행인 `(time, topic, count, share, words)` 열 묶음을 돌려준다.
`DataFrame(...)`으로 바로 바꿀 수 있다. `share`는 이상치를 포함한 그 기간 전체 문서 대비 비율이고,
`words`는 그 기간 안에서 뽑은 토픽의 상위 단어 `n`개다.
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
