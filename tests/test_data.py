import pandas as pd

from word_embeddings_bbc.data import (
    flatten_keywords,
    split_train_test,
    tokenize,
    top_terms_per_topic,
)


def test_tokenize_lowercases_and_drops_stopwords_and_punctuation():
    assert tokenize("The Football club WON 3-1, and the fans cheered!") == [
        "football",
        "club",
        "won",
        "fans",
        "cheered",
    ]


def test_tokenize_handles_non_string_input():
    assert tokenize(None) == []  # "none" est un stopword
    assert tokenize(12345) == []


def test_top_terms_per_topic_finds_distinctive_words():
    df = pd.DataFrame(
        {
            "text": ["goal match league striker"] * 6 + ["shares market profit bank"] * 6,
            "topic": ["sport"] * 6 + ["business"] * 6,
        }
    )
    terms = top_terms_per_topic(df, top_n=2, min_df=1)
    assert set(terms) == {"sport", "business"}
    assert set(terms["sport"]) <= {"goal", "match", "league", "striker"}
    assert set(terms["business"]) <= {"shares", "market", "profit", "bank"}


def test_flatten_keywords_keeps_alignment():
    words, topics = flatten_keywords({"a": ["x", "y"], "b": ["z"]})
    assert words == ["x", "y", "z"]
    assert topics == ["a", "a", "b"]


def test_split_train_test_is_stratified_and_reproducible():
    df = pd.DataFrame({"text": range(40), "topic": ["a", "b"] * 20})
    train1, test1 = split_train_test(df)
    train2, _ = split_train_test(df)
    assert len(train1) == 30 and len(test1) == 10
    assert test1["topic"].value_counts().to_dict() == {"a": 5, "b": 5}
    assert train1.equals(train2)
