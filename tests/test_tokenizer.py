import pytest

from devagent.context.tokenizer import CodeTokenizer


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "max_steps",
            ["max_steps", "max", "steps"],
        ),
        (
            "readFile",
            ["readfile", "read", "file"],
        ),
        (
            "HTTP2Client",
            ["http2client", "http", "2", "client"],
        ),
    ],
)
def test_identifier_tokenization(
    source,
    expected,
):

    assert CodeTokenizer.tokenize(
        source
    ) == expected


def test_chinese_tokenization():

    tokens = CodeTokenizer.tokenize(
        "代码审查"
    )

    assert tokens == [
        "代",
        "码",
        "审",
        "查",
        "代码",
        "码审",
        "审查",
    ]


def test_term_frequency_preserved():

    tokens = CodeTokenizer.tokenize(
        "return return RETURN"
    )

    assert tokens == [
        "return",
        "return",
        "return",
    ]


def test_empty_and_punctuation():

    assert CodeTokenizer.tokenize(
        ""
    ) == []

    assert CodeTokenizer.tokenize(
        "___ !@#$%^&*"
    ) == []
