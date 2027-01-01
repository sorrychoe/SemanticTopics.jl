using KiwiKorean: nouns
using SemanticTopics, Random, Test
using SemanticTopics: TopicModel, document_term_matrix, normalized, density_clusters

# Three documents in two topics; embeddings are only placeholders here.
const DOCS = [["a", "a", "b"], ["a", "c"], ["b", "c", "c", "c"]]
# A model with given labels, skipping UMAP and clustering
fit_labels(docs, emb, labels) = TopicModel(document_term_matrix(docs)..., normalized(emb, length(docs)), labels)
model(docs, labels) = fit_labels(docs, ones(Float32, 2, length(docs)), labels)

# `k` well-separated groups of `n` documents, each with its own three words.
function blobs(k, n; dim=20)
    truth = repeat(1:k; inner=n)
    centers = randn(dim, k)
    docs = [["w$(t)_$(rand(1:3))" for _ in 1:8] for t in truth]
    docs, centers[:, truth] .+ 0.1 .* randn(dim, k * n), truth
end
# Same grouping, whatever the numbering
same_groups(a, b) = length(unique(zip(a, b))) == length(unique(a)) == length(unique(b))

@testset "SemanticTopics" begin

@testset "document-term matrix keeps empty and missing documents as empty columns" begin
    vocab, dtm = document_term_matrix([["b", "a", "b"], String[], missing])
    @test vocab == ["a", "b"]
    @test dtm == [1 0 0; 2 0 0]
    @test_throws ArgumentError document_term_matrix(["not tokenized"])
end

@testset "words can be any string-like type, and missing words are skipped" begin
    @test document_term_matrix([split("b a b"), [:a], ["a", missing]]) == (["a", "b"], [1 1 1; 2 0 0])
end

@testset "c-TF-IDF matches the formula by hand" begin
    m = model(DOCS, [1, 1, 2])
    # topic 1: a=3 b=1 c=1; topic 2: b=1 c=3; mean words per topic A = 4.5
    @test first.(topwords(m, 1)) == ["a", "b", "c"]
    @test last.(topwords(m, 1)) ≈ [3/5 * log(1 + 4.5/3), 1/5 * log(1 + 4.5/2), 1/5 * log(1 + 4.5/4)]
    @test only(topwords(m, 2; n=1)).second ≈ 3/4 * log(1 + 4.5/4)
    @test first.(first.(topwords(m))) == ["a", "c"]
end

@testset "outliers count as a class for word rarity but are not a topic" begin
    m = model([DOCS; [["a", "a", "a"]]], [1, 1, 2, -1])
    @test ntopics(m) == 1 + 1
    @test topics(m) == [1, 1, 2, 0]
    @test topwords(m, 1)[1].second ≈ 3/5 * log(1 + 4/6)  # A = 12 words / 3 classes, f_a = 6
end

@testset "topics are numbered from the largest" begin
    m = model([["x"], ["y"], ["y"], ["z"]], [7, 3, 3, -1])
    @test topics(m) == [2, 1, 1, 0]
    info = topicinfo(m; n=1)
    @test info.topic == [1, 2, 0]
    @test info.size == [2, 1, 1]
    @test info.words == [["y"], ["x"], String[]]
    @test sprint(show, m) == "TopicModel(2 topics, 4 documents, 1 outliers)"
end

@testset "changing the result of topics leaves the model as it is" begin
    m = model(DOCS, [1, 1, 2])
    topics(m)[1] = 2
    @test topics(m) == [1, 1, 2]
end

@testset "degenerate models" begin
    @test topwords(model([["a"], String[]], [1, 2]), 2) == []       # topic without words
    @test ntopics(model([["a"], ["b"]], [-1, -1])) == 0
    @test_throws ArgumentError topwords(model(DOCS, [1, 1, 2]), 3)
end

@testset "fit finds separated groups with HDBSCAN" begin
    Random.seed!(1)
    docs, emb, truth = blobs(4, 60)
    m = fit(TopicModel, docs, emb)
    clustered = topics(m) .> 0
    @test ntopics(m) == 4
    @test count(clustered) > 0.9 * length(docs)
    @test same_groups(topics(m)[clustered], truth[clustered])
    # every topic is described only by its own group's words
    @test all(allequal(first(split(w, '_')) for w in first.(ws)) for ws in topwords(m))
end

@testset "min_samples means the same as in Python's hdbscan" begin
    # Labels from hdbscan 0.8.44 with min_cluster_size=4, min_samples=4; they differ for 3 and 5.
    x = Float32[8.3 9.3 11.0 8.7 8.2 7.8 6.2 8.7 6.8 7.4 7.6 7.6 7.8 6.0 5.4 6.4 5.3 6.1 7.3 6.7 6.8
                4.1 2.7 2.7 6.3 3.7 3.9 3.0 8.8 9.0 8.8 6.9 7.9 8.6 8.5 6.5 6.3 7.1 6.8 4.4 4.9 6.9]
    python = [0, -1, -1, -1, 0, 0, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1]
    z = density_clusters(x, 4, 4)
    @test (z .== 0) == (python .== -1)
    @test same_groups(z, python)
end

@testset "fit with k uses k-means and leaves no outliers" begin
    Random.seed!(1)
    docs, emb, truth = blobs(4, 60)
    m = fit(TopicModel, docs, emb; k=4)
    @test ntopics(m) == 4 && !(0 in topics(m))
    @test same_groups(topics(m), truth)
end

@testset "fit is reproducible with Random.seed!" begin
    docs, emb, _ = blobs(3, 40)
    run() = (Random.seed!(7); topics(fit(TopicModel, docs, emb)))
    @test run() == run()
end

@testset "fit passes its options on" begin
    # Without structure in the data, every option changes the result for the same seed.
    Random.seed!(1)
    emb = randn(20, 300)
    docs = fill(["a"], 300)
    run(; kw...) = (Random.seed!(1); topics(fit(TopicModel, docs, emb; kw...)))
    @test count(==(0), run(min_samples=2)) < count(==(0), run(min_samples=40))
    @test run(k=5) != run(k=5, n_neighbors=Int32(40))
    @test run(k=5) != run(k=5, n_components=Int32(2))
end

@testset "fit can find no topics at all" begin
    # 120 documents cannot split into two topics of at least 100 each.
    m = fit(TopicModel, fill(["a"], 120), randn(20, 120); min_topic_size=100)
    @test ntopics(m) == 0 && all(==(0), topics(m))
    @test topicinfo(m) == (topic=[0], size=[120], words=[String[]])
end

@testset "fit does not modify its input and accepts Float32" begin
    docs, emb, _ = blobs(3, 40)
    emb32 = Float32.(emb)
    before = copy(emb32)
    fit(TopicModel, docs, emb32; k=3)
    @test emb32 == before
end

@testset "fit rejects bad input" begin
    docs, emb, _ = blobs(3, 40)
    @test_throws "permutedims" fit(TopicModel, docs, permutedims(emb))
    @test_throws DimensionMismatch fit(TopicModel, docs[1:50], emb)
    @test_throws ArgumentError fit(TopicModel, docs, replace(emb, emb[1] => NaN))
    zeroed = copy(emb); zeroed[:, 3] .= 0
    @test_throws "3" fit(TopicModel, docs, zeroed)
    @test_throws ArgumentError fit(TopicModel, docs[1:10], emb[:, 1:10])      # fewer than n_neighbors
    @test_throws ArgumentError fit(TopicModel, docs, emb; k=0)
    @test_throws ArgumentError fit(TopicModel, docs, emb; k=121)
    @test_throws ArgumentError fit(TopicModel, docs, emb; min_topic_size=1)
    @test_throws "min_topic_size must be between 2 and 119" fit(TopicModel, docs, emb; min_topic_size=500)
    @test_throws ArgumentError fit(TopicModel, docs, emb; min_samples=120)   # only 119 others
    @test_throws ArgumentError fit(TopicModel, join.(docs, " "), emb)
end

# Two topics along the axes, one outlier near each axis
axes_emb = Float32[1.0 1.0 0.9 0.0 0.1 0.9 0.6
                     0.0 0.1 0.4 1.0 1.0 0.1 0.8]
axes_docs = [["x"], ["x"], ["x"], ["y"], ["y"], ["x", "p"], ["y", "q"]]
axes_model() = fit_labels(axes_docs, axes_emb, [1, 1, 1, 2, 2, 0, 0])

@testset "representative_docs are nearest the topic's center" begin
    m = axes_model()
    @test representative_docs(m, 1; n=1) == [2]          # between documents 1 and 3
    @test representative_docs(m, 2; n=9) |> sort == [4, 5]
    @test_throws ArgumentError representative_docs(m, 0)
end

@testset "reduce_outliers assigns outliers to the most similar topic" begin
    m = axes_model()
    r = reduce_outliers(m)
    @test topics(r) == [1, 1, 1, 2, 2, 1, 2]
    @test "p" in first.(topwords(r, 1))                  # words are recomputed
    @test topics(m) == [1, 1, 1, 2, 2, 0, 0]             # original untouched
    @test topics(reduce_outliers(m; threshold=0.95)) == [1, 1, 1, 2, 2, 1, 0]
    @test topics(reduce_outliers(r)) == topics(r)
    @test_throws ArgumentError reduce_outliers(fit_labels(axes_docs, axes_emb, zeros(Int, 7)))
end

@testset "reduce_outliers includes the threshold itself" begin
    m = fit_labels([["a"], ["a"], ["b"]], Float32[1 1 1; 0 0 0], [1, 1, 0])
    @test topics(reduce_outliers(m; threshold=1)) == [1, 1, 1]
end

@testset "a topic whose embeddings cancel out does not block the others" begin
    # Topic 1 has no direction; the outlier is close to topic 2.
    m = fit_labels([["a"], ["a"], ["b"], ["b"], ["c"]], Float32[1 -1 0 0 0.1; 0 0 1 1 1], [1, 1, 2, 2, 0])
    @test topics(reduce_outliers(m)) == [2, 2, 1, 1, 1]  # topic 2 is now the largest
    @test sort(representative_docs(m, 1)) == [1, 2]
end

@testset "merge_topics joins groups and renumbers by size" begin
    docs = [["a"], ["a"], ["a"], ["b"], ["b"], ["c"], ["d"], ["o"]]
    m = fit_labels(docs, ones(Float32, 2, 8), [1, 1, 1, 2, 2, 3, 4, 0])
    @test topics(merge_topics(m, [2, 3, 4])) == [2, 2, 2, 1, 1, 1, 1, 0]
    @test topics(merge_topics(m, [[1, 3], [2, 4]])) == [1, 1, 1, 2, 2, 1, 2, 0]
    @test first.(topwords(merge_topics(m, [2, 3]), 1)) |> sort == ["a"]
    @test_throws ArgumentError merge_topics(m, [1, 5])
    @test_throws ArgumentError merge_topics(m, [0, 1])
    @test_throws ArgumentError merge_topics(m, [[1, 2], [2, 3]])
    @test_throws ArgumentError merge_topics(m, [1.5, 2])
    @test_throws ArgumentError merge_topics(m, [1, [2, 3]])
    @test topics(merge_topics(m, [])) == topics(m)
    @test topics(merge_topics(m, [[3, 4], []])) == [1, 1, 1, 2, 2, 3, 3, 0]
end

@testset "topics_over_time counts documents and ranks words per period" begin
    docs = [["a"], ["a", "a", "a", "x"], ["b"], ["a", "y", "y"], ["o"], ["a"]]
    m = model(docs, [1, 1, 2, 1, 0, 1])
    t = topics_over_time(m, ["2026-01", "2026-01", "2026-01", "2026-02", "2026-02", missing]; n=1)
    @test t.time == ["2026-01", "2026-01", "2026-02", "2026-02"]
    @test t.topic == [1, 2, 1, 2]
    @test t.count == [2, 1, 1, 0]                 # zero rows are kept for plotting
    @test t.share ≈ [2/3, 1/3, 1/2, 0]            # share of all documents, outliers included
    @test t.words == [["a"], ["b"], ["y"], String[]]
    @test eltype(t.time) == String
    @test_throws DimensionMismatch topics_over_time(m, ["2026-01"])
end

@testset "topics_over_time sorts the periods" begin
    t = topics_over_time(model([["a"], ["b"], ["a"]], [1, 1, 1]), [2026, 2024, 2025])
    @test t.time == [2024, 2025, 2026]
    @test first.(t.words) == ["b", "a", "a"]
end

@testset "Korean text through KiwiKorean gives topic words without particles" begin
    Random.seed!(1)
    economy = ["은행이 금리를 올렸다", "금리는 은행에서 정한다", "은행의 금리가 내렸다"]
    sports = ["선수가 경기에서 이겼다", "경기를 뛴 선수들", "선수는 경기에 나섰다"]
    texts = [repeat(economy, 10); repeat(sports, 10)]
    emb = [repeat([1.0, 0, 0], 1, 30) repeat([0, 1.0, 0], 1, 30)] .+ 0.05 .* randn(3, 60)
    m = fit(TopicModel, nouns.(texts), emb; k=2, n_components=2)
    @test Set(Set(first.(ws)) for ws in topwords(m; n=2)) == Set([Set(["은행", "금리"]), Set(["경기", "선수"])])
end

end
