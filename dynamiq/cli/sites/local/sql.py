"""What a publish refuses in an SQL file because Dynamiq runs all new files in one transaction.

A port of the check in Dynamiq's server, so that `dynamiq site dev` refuses the same files. It
reads statements by their words, the way Postgres splits them: a semicolon in a string, a quoted
name, a comment, parentheses or the body of a function ends nothing.
"""

from dataclasses import dataclass, field


@dataclass
class Statement:
    line: int = 0
    words: list[str] = field(default_factory=list)
    meta: bool = False
    unclosed: bool = False

    def starts(self, *words: str) -> bool:
        return self.words[: len(words)] == list(words)

    def makes_function(self) -> bool:
        words = self.words[3:4] if self.starts("CREATE", "OR", "REPLACE") else self.words[1:2]
        return self.starts("CREATE") and words in (["FUNCTION"], ["PROCEDURE"])

    def reindexes_many(self) -> bool:
        """Whether it is a REINDEX of more than a table or an index. Its options can come first."""
        if not self.starts("REINDEX"):
            return False
        words = self.words[1:]
        if words[:1] == ["("] and ")" in words:
            words = words[words.index(")") + 1 :]
        return words[:1] in (["SCHEMA"], ["DATABASE"], ["SYSTEM"])


def problems(sql: str) -> list[tuple[int, str]]:
    """The line and the reason of every statement that cannot run in the shared transaction."""
    out = []
    for statement in split(sql):
        reason = _refusal(statement)
        if reason:
            out.append((statement.line, reason))
    return out


def _refusal(s: Statement) -> str:
    w = s.words
    if s.meta:
        return '"\\" commands work only in psql'
    if s.unclosed:
        return "a quote, a comment or the BEGIN of a function is not closed"
    if s.starts("BEGIN") or s.starts("START", "TRANSACTION"):
        return f"remove {w[0]}, Dynamiq starts the transaction"
    if any(s.starts(*x) for x in (("COMMIT",), ("END",), ("ROLLBACK",), ("ABORT",), ("PREPARE", "TRANSACTION"))):
        return f"remove {w[0]}, Dynamiq ends the transaction"
    if s.starts("SAVEPOINT") or s.starts("RELEASE"):
        return f"remove {w[0]}, all files share one transaction"
    if (
        s.starts("CREATE", "INDEX", "CONCURRENTLY")
        or s.starts("CREATE", "UNIQUE", "INDEX", "CONCURRENTLY")
        or s.starts("DROP", "INDEX", "CONCURRENTLY")
        or ((s.starts("REINDEX") or s.starts("ALTER", "TABLE")) and "CONCURRENTLY" in w)
    ):
        return "remove CONCURRENTLY, it cannot run in a transaction"
    outside = (
        ("VACUUM",),
        ("CREATE", "DATABASE"),
        ("DROP", "DATABASE"),
        ("CREATE", "TABLESPACE"),
        ("DROP", "TABLESPACE"),
        ("ALTER", "SYSTEM"),
        ("DISCARD", "ALL"),
    )
    if any(s.starts(*x) for x in outside) or s.reindexes_many():
        return f"{w[0]} cannot run in a transaction"
    if s.starts("COPY") and "STDIN" in w:
        return "use INSERT, as COPY ... FROM STDIN needs psql"
    return ""


def _word_start(c: str) -> bool:
    return c == "_" or ord(c) >= 0x80 or c.isascii() and c.isalpha()


def _word_part(c: str) -> bool:
    return _word_start(c) or c == "$" or c.isascii() and c.isdigit()


class _Lexer:
    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.pos = 0
        self.line = 1
        self.statements: list[Statement] = []
        self._reset()

    def _reset(self) -> None:
        self.current = Statement()
        self.started = False
        self.parens = 0
        # Whether this is a function body of the form BEGIN ATOMIC ... END, whose semicolons do not
        # end the statement.
        self.in_body = False
        # The word before the current one, or ";" where a statement of a function body starts. It is
        # empty after anything else.
        self.previous = ""

    def run(self) -> list[Statement]:
        sql = self.sql
        while self.pos < len(sql):
            c = sql[self.pos]
            if c in " \t\r\n\f\v":
                self.skip(1)
            elif sql.startswith("--", self.pos):
                self.skip_comment_line()
            elif sql.startswith("/*", self.pos):
                self.comment()
            elif c in "'\"":
                self.quoted(c, escapes=False)
            elif c in "eE" and sql.startswith("'", self.pos + 1):
                self.start()
                self.skip(1)
                self.quoted("'", escapes=True)
            elif c == "$":
                self.dollar()
            elif c == ";":
                self.skip(1)
                self.previous = ";" if self.in_body and self.parens == 0 else ""
                if self.parens == 0 and not self.in_body:
                    self.end()
            elif c == "\\":
                self.start()
                self.current.meta = True
                self.skip_line()
                self.end()
            elif _word_start(c):
                self.word()
            else:
                self.sign(c)
        self.current.unclosed = self.current.unclosed or self.in_body
        self.end()
        return self.statements

    def sign(self, c: str) -> None:
        self.start()
        if c in "([":
            if c == "(" and self.current.starts("REINDEX"):
                self.add(c)
            self.parens += 1
        elif c in ")]":
            self.parens = max(0, self.parens - 1)
            if c == ")" and self.current.starts("REINDEX"):
                self.add(c)
        elif c == ",":
            self.add(",")
        self.skip(1)

    def word(self) -> None:
        previous = self.previous
        self.start()
        n = 1
        while self.pos + n < len(self.sql) and _word_part(self.sql[self.pos + n]):
            n += 1
        word = self.sql[self.pos : self.pos + n].upper()
        self.skip(n)
        self.previous = word
        if self.in_body:
            # Anywhere else END closes a CASE or is a name.
            if word == "END" and previous == ";":
                self.in_body = False
            return
        self.add(word)
        # BEGIN alone can be a name.
        if word == "ATOMIC" and previous == "BEGIN" and self.parens == 0 and self.current.makes_function():
            self.in_body, self.previous = True, ";"

    def add(self, word: str) -> None:
        # What a WITH does and the options of a REINDEX stand in parentheses, so there they count too.
        if self.parens == 0 or self.current.starts("WITH") or self.current.starts("REINDEX"):
            self.current.words.append(word)

    def comment(self) -> None:
        depth = 0
        i = self.pos
        while i + 1 < len(self.sql):
            pair = self.sql[i : i + 2]
            if pair == "/*":
                depth += 1
                i += 2
            elif pair == "*/":
                depth -= 1
                i += 2
                if depth == 0:
                    self.skip(i - self.pos)
                    return
            else:
                i += 1
        self.unclosed()

    def quoted(self, quote: str, escapes: bool) -> None:
        self.start()
        i = self.pos + 1
        while i < len(self.sql):
            if escapes and self.sql[i] == "\\":
                i += 1
            elif self.sql[i] == quote and i + 1 < len(self.sql) and self.sql[i + 1] == quote:
                i += 1
            elif self.sql[i] == quote:
                self.skip(i + 1 - self.pos)
                return
            i += 1
        self.unclosed()

    def skip_line(self) -> None:
        i = self.sql.find("\n", self.pos)
        self.skip((len(self.sql) if i < 0 else i) - self.pos)

    def skip_comment_line(self) -> None:
        """Skips a comment that a carriage return ends too."""
        while self.pos < len(self.sql) and self.sql[self.pos] not in "\r\n":
            self.pos += 1

    def dollar(self) -> None:
        """Skips a string between two of the same $tag$, or a parameter such as $1."""
        self.start()
        sql, pos = self.sql, self.pos
        n = 1
        while pos + n < len(sql) and _word_part(sql[pos + n]) and sql[pos + n] != "$":
            n += 1
        if pos + n == len(sql) or sql[pos + n] != "$" or (n > 1 and not _word_start(sql[pos + 1])):
            self.skip(n)
            return
        tag = sql[pos : pos + n + 1]
        i = sql.find(tag, pos + len(tag))
        if i < 0:
            self.unclosed()
            return
        self.skip(i + len(tag) - pos)

    def unclosed(self) -> None:
        self.start()
        self.current.unclosed = True
        self.skip(len(self.sql) - self.pos)

    def start(self) -> None:
        self.previous = ""
        if not self.started:
            self.started = True
            self.current.line = self.line

    def end(self) -> None:
        if self.started:
            self.statements.append(self.current)
        self._reset()

    def skip(self, n: int) -> None:
        self.line += self.sql.count("\n", self.pos, self.pos + n)
        self.pos += n


def split(sql: str) -> list[Statement]:
    return _Lexer(sql).run()
