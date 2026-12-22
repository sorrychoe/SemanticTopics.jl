using SemanticTopics, Test
using SemanticTopics: TopicModel, document_term_matrix

# Three documents in two topics; embeddings are only placeholders here.
# 문서 3개, 토픽 2개. 여기서 임베딩은 자리만 채운다.
const DOCS = [["a", "a", "b"], ["a", "c"], ["b", "c", "c", "c"]]
model(docs, labels; emb=ones(Float32, 2, length(docs))) = TopicModel(document_term_matrix(docs)..., emb, labels)

@testset "SemanticTopics" begin

@testset "document-term matrix keeps empty and missing documents as empty columns" begin
    vocab, dtm = document_term_matrix([["b", "a", "b"], String[], missing])
    @test vocab == ["a", "b"]
    @test dtm == [1 0 0; 2 0 0]
    @test_throws ArgumentError document_term_matrix(["not tokenized"])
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

@testset "degenerate models" begin
    @test topwords(model([["a"], String[]], [1, 2]), 2) == []       # topic without words
    @test ntopics(model([["a"], ["b"]], [-1, -1])) == 0
    @test_throws ArgumentError topwords(model(DOCS, [1, 1, 2]), 3)
end

end
