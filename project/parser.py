from antlr4 import (
    CommonTokenStream,
    InputStream,
    ParserRuleContext,
    ParseTreeListener,
    ParseTreeVisitor,
    ParseTreeWalker,
    Token,
)
from antlr4.error.ErrorListener import ErrorListener

from project.generated.GraphQueryLexer import GraphQueryLexer
from project.generated.GraphQueryParser import GraphQueryParser


class _ErrorListener(ErrorListener):
    def __init__(self) -> None:
        self.has_errors = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.has_errors = True


class _NodeCounter(ParseTreeVisitor):
    def visitChildren(self, node) -> int:
        return 1 + sum(self.visit(child) for child in node.getChildren())

    def visitTerminal(self, node) -> int:
        return 1

    def visitErrorNode(self, node) -> int:
        return 1


class _ProgramWriter(ParseTreeListener):
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.position = 0

    def visitTerminal(self, node) -> None:
        token = node.symbol
        if token.tokenIndex < 0:
            return

        # Restore skipped whitespace before each token, including the final EOF.
        source = token.getInputStream()
        self.parts.append(source.getText(self.position, token.start - 1))
        if token.type != Token.EOF:
            self.parts.append(node.getText())
        self.position = token.stop + 1


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    """Parse the entire program, reporting lexer and parser errors as False."""
    errors = _ErrorListener()
    lexer = GraphQueryLexer(InputStream(program))
    parser = GraphQueryParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(errors)
    tree = parser.prog()
    return tree, not errors.has_errors


def nodes_count(tree: ParserRuleContext) -> int:
    """Count rule and token nodes, including EOF and error nodes."""
    return _NodeCounter().visit(tree)


def tree_to_program(tree: ParserRuleContext) -> str:
    """Restore the original program, including leading and trailing whitespace."""
    writer = _ProgramWriter()
    ParseTreeWalker.DEFAULT.walk(writer, tree)
    return "".join(writer.parts)
