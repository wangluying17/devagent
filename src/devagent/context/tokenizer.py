import re


TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+"
)

IDENTIFIER_PATTERN = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)"
    r"|[A-Z]?[a-z]+"
    r"|[A-Z]+"
    r"|[0-9]+"
)


class CodeTokenizer:

    @staticmethod
    def tokenize(text: str) -> list[str]:

        tokens: list[str] = []

        for match in TOKEN_PATTERN.finditer(text):

            value = match.group()

            if value.isascii():

                # ignore standalone underscores
                if not value.strip("_"):
                    continue

                # preserve the complete identifier
                full = value.casefold()

                # split code identifiers into components
                parts = [
                    item.casefold()
                    for item in IDENTIFIER_PATTERN.findall(
                        value
                    )
                ]

                # deduplicate within a single identifier
                expanded = dict.fromkeys([
                    full,
                    *parts,
                ])

                tokens.extend(expanded)

            else:

                # preserve individual chinese characters
                tokens.extend(value)

                # generate chinese character bigrams
                tokens.extend(
                    value[index:index + 2]
                    for index in range(
                        len(value) - 1
                    )
                )

        return tokens
