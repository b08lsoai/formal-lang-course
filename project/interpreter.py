from networkx import MultiDiGraph

from project.generated.GraphQueryParser import GraphQueryParser
from project.generated.GraphQueryVisitor import GraphQueryVisitor
from project.gll_cfpq import gll_based_cfpq
from project.ms_bfs_rpq import ms_bfs_based_rpq
from project.parser import program_to_tree
from project.path_patterns import PatternCompiler
from project.type_inference import Type, TypeChecker

QueryResult = set[int] | set[tuple[int, int]]


class _Interpreter(GraphQueryVisitor):
    def __init__(self, checker: TypeChecker) -> None:
        self.checker = checker
        self.references = checker.references
        self.bindings = {}
        self.results: dict[str, QueryResult] = {}

    def visitProg(self, ctx: GraphQueryParser.ProgContext) -> dict[str, QueryResult]:
        for statement in ctx.stmt():
            self.visit(statement)
        return self.results

    def visitDeclare(self, ctx: GraphQueryParser.DeclareContext) -> None:
        self.bindings[ctx] = MultiDiGraph()

    def visitBind(self, ctx: GraphQueryParser.BindContext) -> None:
        name = ctx.VAR().getText()
        # Path expressions are compiled on demand at the query site.
        if self.checker.definition_types[ctx] in (Type.FA, Type.RSM):
            return
        value = self.visit(ctx.expr())
        self.bindings[ctx] = value
        if ctx.expr().select() is not None:
            self.results[name] = value

    def visitExpr(self, ctx: GraphQueryParser.ExprContext):
        if ctx.NUM() is not None:
            return int(ctx.NUM().getText())
        if ctx.CHAR() is not None:
            return ctx.CHAR().getText()[1:-1]
        if ctx.VAR() is not None:
            definition = self.references[ctx]
            if definition not in self.bindings:
                return self.visit(definition.expr())
            return self.bindings[definition]
        return self.visit(ctx.getChild(0))

    def visitEdge_expr(self, ctx: GraphQueryParser.Edge_exprContext):
        return tuple(self.visit(expr) for expr in ctx.expr())

    def visitSet_expr(self, ctx: GraphQueryParser.Set_exprContext) -> frozenset:
        values = (self.visit(expr) for expr in ctx.expr())
        # A query result must be hashable when used as a set element.
        return frozenset(frozenset(v) if isinstance(v, set) else v for v in values)

    def visitAdd(self, ctx: GraphQueryParser.AddContext) -> None:
        graph = self.bindings[self.references[ctx]]
        value = self.visit(ctx.expr())
        if ctx.item.text == "vertex":
            graph.add_node(value)
        else:
            source, label, target = value
            graph.add_edge(source, target, key=label, label=label)

    def visitRemove(self, ctx: GraphQueryParser.RemoveContext) -> None:
        graph = self.bindings[self.references[ctx]]
        value = self.visit(ctx.expr())
        kind = ctx.item.text
        if kind == "edge":
            source, label, target = value
            graph.remove_edges_from([(source, target, label)])
        elif kind == "vertex":
            graph.remove_nodes_from([value])
        else:
            graph.remove_nodes_from(value)

    def visitSelect(self, ctx: GraphQueryParser.SelectContext) -> QueryResult:
        source = ctx.origin.text
        target = ctx.destination.text
        graph = self.bindings[self.references[ctx]]
        filters = {}
        for vertex_filter in ctx.v_filter():
            name = vertex_filter.VAR().getText()
            values = set(self.visit(vertex_filter.expr()))
            filters[name] = filters[name] & values if name in filters else values

        # A filter may be the only mention of an isolated vertex in the program.
        missing = set().union(*filters.values()).difference(graph)
        if missing:
            graph = graph.copy()
            graph.add_nodes_from(missing)
        vertices = set(graph)
        starts = filters.get(source, vertices)
        finals = filters.get(target, vertices)
        if not starts or not finals:
            return set()

        pattern = PatternCompiler(self.references).compile(ctx.expr())
        query = ms_bfs_based_rpq if isinstance(pattern, str) else gll_based_cfpq
        pairs = query(pattern, graph, starts, finals)
        if source == target:
            pairs = {(u, v) for u, v in pairs if u == v}
        # Distinct endpoints always yield (source, target) pairs.
        returned = [token.text for token in ctx.output]
        if len(set(returned)) == 2:
            return pairs
        values = {u if returned[0] == source else v for u, v in pairs}
        if len(returned) == 1:
            return values
        return {(v, v) for v in values}


def execute_tree(tree: GraphQueryParser.ProgContext) -> dict[str, QueryResult]:
    """Type-check a parsed program before executing its statements."""
    checker = TypeChecker()
    checker.visit(tree)
    return _Interpreter(checker).visit(tree)


def exec_program(program: str) -> dict[str, QueryResult]:
    """Return the results of direct select bindings."""
    tree, valid = program_to_tree(program)
    if not valid:
        raise SyntaxError("Invalid graph query syntax.")
    return execute_tree(tree)
