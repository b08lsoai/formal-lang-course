from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from antlr4 import ParserRuleContext

from project.generated.GraphQueryParser import GraphQueryParser
from project.generated.GraphQueryVisitor import GraphQueryVisitor
from project.parser import program_to_tree


class Type(Enum):
    INT = "int"
    CHAR = "char"
    GRAPH = "graph"
    EDGE = "(int, char, int)"
    VERTEX_PAIR = "(int, int)"
    FA = "FA"
    RSM = "RSM"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class SetType:
    element_type: Type | SetType

    def __str__(self) -> str:
        return f"set<{self.element_type}>"


ValueType = Type | SetType
_Definition = GraphQueryParser.BindContext | GraphQueryParser.DeclareContext
VERTEX_SET = SetType(Type.INT)
PAIR_SET = SetType(Type.VERTEX_PAIR)


class TypeInferenceError(TypeError):
    def __init__(self, context: ParserRuleContext, message: str) -> None:
        self.line = context.start.line
        self.column = context.start.column + 1
        super().__init__(f"Line {self.line}, column {self.column}: {message}")


def _require_type(
    actual: ValueType, expected: ValueType, context: ParserRuleContext
) -> None:
    if actual != expected:
        raise TypeInferenceError(context, f"Expected {expected}, got {actual}.")


def _language_type(actual: ValueType, context: ParserRuleContext) -> Type:
    if actual == Type.CHAR:
        return Type.FA
    if actual not in (Type.FA, Type.RSM):
        raise TypeInferenceError(context, f"Expected a path pattern, got {actual}.")
    return actual


def _is_pattern(expression: GraphQueryParser.ExprContext) -> bool:
    return (
        expression.CHAR() is not None
        or expression.VAR() is not None
        or expression.regexp() is not None
    )


class TypeChecker(GraphQueryVisitor):
    def __init__(self) -> None:
        self.types: dict[str, ValueType] = {}
        self.references: dict[ParserRuleContext, _Definition] = {}
        self._definitions: dict[str, list[_Definition]] = {}
        self.definition_types: dict[ParserRuleContext, ValueType] = {}
        self._active: set[ParserRuleContext] = set()
        self._binding: GraphQueryParser.BindContext | None = None

    def visitProg(self, ctx: GraphQueryParser.ProgContext) -> dict[str, ValueType]:
        for statement in ctx.stmt():
            definition = statement.bind() or statement.declare()
            if definition is not None:
                name = definition.VAR().getText()
                self._definitions.setdefault(name, []).append(definition)

        self.visitChildren(ctx)
        return self.types

    def _resolve(self, definition: _Definition) -> ValueType:
        if definition in self.definition_types:
            return self.definition_types[definition]
        if definition in self._active:
            return Type.RSM
        if isinstance(definition, GraphQueryParser.DeclareContext):
            return Type.GRAPH

        previous = self._binding
        self._binding = definition
        self._active.add(definition)
        try:
            result = self.visit(definition.expr())
            self.definition_types[definition] = result
            return result
        finally:
            self._active.remove(definition)
            self._binding = previous

    def _lookup(self, name: str, context: ParserRuleContext) -> ValueType:
        definitions = self._definitions.get(name, [])
        statement = self._binding or context
        for definition in reversed(definitions):
            if definition.start.tokenIndex < statement.start.tokenIndex:
                self.references[context] = definition
                return self._resolve(definition)

        # Only path patterns can refer to themselves or to later rules.
        if definitions and self._binding and _is_pattern(self._binding.expr()):
            first = definitions[0]
            if isinstance(first, GraphQueryParser.BindContext) and _is_pattern(
                first.expr()
            ):
                kind = self._resolve(first)
                if kind in (Type.CHAR, Type.FA, Type.RSM):
                    self.references[context] = first
                    return kind
        raise TypeInferenceError(context, f"Unknown variable '{name}'.")

    def visitDeclare(self, ctx: GraphQueryParser.DeclareContext) -> None:
        self.types[ctx.VAR().getText()] = Type.GRAPH

    def visitBind(self, ctx: GraphQueryParser.BindContext) -> None:
        self.types[ctx.VAR().getText()] = self._resolve(ctx)

    def visitExpr(self, ctx: GraphQueryParser.ExprContext) -> ValueType:
        if ctx.NUM() is not None:
            return Type.INT
        if ctx.CHAR() is not None:
            return Type.CHAR
        if ctx.VAR() is not None:
            return self._lookup(ctx.VAR().getText(), ctx)
        return self.visit(ctx.getChild(0))

    def visitEdge_expr(self, ctx: GraphQueryParser.Edge_exprContext) -> Type:
        for expression, expected in zip(ctx.expr(), (Type.INT, Type.CHAR, Type.INT)):
            _require_type(self.visit(expression), expected, expression)
        return Type.EDGE

    def visitSet_expr(self, ctx: GraphQueryParser.Set_exprContext) -> SetType:
        element_type = self.visit(ctx.expr(0))
        scalar_type = element_type
        while isinstance(scalar_type, SetType):
            scalar_type = scalar_type.element_type
        if scalar_type in (Type.FA, Type.RSM, Type.GRAPH):
            raise TypeInferenceError(
                ctx, f"A set cannot contain values of type {element_type}."
            )
        for expression in ctx.expr()[1:]:
            _require_type(self.visit(expression), element_type, expression)
        return SetType(element_type)

    def visitRegexp(self, ctx: GraphQueryParser.RegexpContext) -> Type:
        if ctx.CHAR() is not None:
            return Type.FA
        if ctx.VAR() is not None:
            return _language_type(self._lookup(ctx.VAR().getText(), ctx), ctx)

        operands = ctx.regexp()
        left = _language_type(self.visit(operands[0]), operands[0])
        if ctx.repetition_range() is not None:
            self.visit(ctx.repetition_range())
        if len(operands) == 1:
            return left

        right = _language_type(self.visit(operands[1]), operands[1])
        if ctx.operator.text == "&" and left == right == Type.RSM:
            raise TypeInferenceError(
                ctx, "Intersection of two context-free patterns is not supported."
            )
        return Type.RSM if Type.RSM in (left, right) else Type.FA

    def visitRepetition_range(
        self, ctx: GraphQueryParser.Repetition_rangeContext
    ) -> None:
        bounds = [int(number.getText()) for number in ctx.NUM()]
        if len(bounds) == 2 and bounds[0] > bounds[1]:
            raise TypeInferenceError(
                ctx, "The repetition upper bound must be at least the lower bound."
            )

    def _graph_update(self, ctx: ParserRuleContext) -> None:
        _require_type(self._lookup(ctx.VAR().getText(), ctx), Type.GRAPH, ctx)
        expected = {"vertex": Type.INT, "edge": Type.EDGE, "vertices": VERTEX_SET}
        _require_type(self.visit(ctx.expr()), expected[ctx.item.text], ctx.expr())

    def visitAdd(self, ctx: GraphQueryParser.AddContext) -> None:
        self._graph_update(ctx)

    def visitRemove(self, ctx: GraphQueryParser.RemoveContext) -> None:
        self._graph_update(ctx)

    def visitSelect(self, ctx: GraphQueryParser.SelectContext) -> SetType:
        endpoints = {ctx.origin.text, ctx.destination.text}
        for token in ctx.output:
            if token.text not in endpoints:
                raise TypeInferenceError(ctx, f"Unknown result vertex '{token.text}'.")
        for restriction in ctx.v_filter():
            name = restriction.VAR().getText()
            if name not in endpoints:
                raise TypeInferenceError(
                    restriction, f"Unknown filter vertex '{name}'."
                )
            expr = restriction.expr()
            _require_type(self.visit(expr), VERTEX_SET, expr)

        _require_type(self._lookup(ctx.network.text, ctx), Type.GRAPH, ctx)
        _language_type(self.visit(ctx.expr()), ctx.expr())
        return VERTEX_SET if len(ctx.output) == 1 else PAIR_SET


def infer_types(tree: ParserRuleContext) -> dict[str, ValueType]:
    """Infer the final binding types, raising TypeInferenceError on a type error.

    The input must be a complete, syntactically valid program tree. Recursive
    grammar rules are represented by RSMs; nonrecursive regular operations by FAs.
    """
    return TypeChecker().visit(tree)


def typing_program(program: str) -> bool:
    """Return whether the program is syntactically valid and well typed."""
    tree, valid = program_to_tree(program)
    if not valid:
        return False
    try:
        infer_types(tree)
    except TypeInferenceError:
        return False
    return True
