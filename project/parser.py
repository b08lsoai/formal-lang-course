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
        self.tokens: list[str] = []

    def visitTerminal(self, node) -> None:
        if node.symbol.type != Token.EOF:
            self.tokens.append(node.getText())


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    """Parse the entire program, reporting lexer and parser errors as False."""
    errors = _ErrorListener()
    lexer = GraphQueryLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = GraphQueryParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.prog()
    return tree, not errors.has_errors


def nodes_count(tree: ParserRuleContext) -> int:
    """Count rule and token nodes, including EOF and error nodes."""
    return _NodeCounter().visit(tree)


def tree_to_program(tree: ParserRuleContext) -> str:
    """Restore the program's tokens, separating them with spaces."""
    writer = _ProgramWriter()
    ParseTreeWalker.DEFAULT.walk(writer, tree)
    return " ".join(writer.tokens)
