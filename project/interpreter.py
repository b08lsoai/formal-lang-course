from networkx import MultiDiGraph

from project.generated.GraphQueryParser import GraphQueryParser
from project.generated.GraphQueryVisitor import GraphQueryVisitor
from project.ms_bfs_rpq import ms_bfs_based_rpq
from project.parser import program_to_tree
from project.type_inference import infer_types

QueryResult = set[int] | set[tuple[int, int]]


class _Interpreter(GraphQueryVisitor):
    def __init__(self) -> None:
        self.bindings = {}
        self.results: dict[str, QueryResult] = {}

    def visitProg(self, ctx: GraphQueryParser.ProgContext) -> dict[str, QueryResult]:
        for statement in ctx.stmt():
            self.visit(statement)
        return self.results

    def visitDeclare(self, ctx: GraphQueryParser.DeclareContext) -> None:
        self.bindings[ctx.VAR().getText()] = MultiDiGraph()

    def visitBind(self, ctx: GraphQueryParser.BindContext) -> None:
        name = ctx.VAR().getText()
        value = self.visit(ctx.expr())
        self.bindings[name] = value
        if ctx.expr().select() is not None:
            self.results[name] = value

    def visitExpr(self, ctx: GraphQueryParser.ExprContext):
        if ctx.NUM() is not None:
            return int(ctx.NUM().getText())
        if ctx.CHAR() is not None:
            return ctx.CHAR().getText()[1:-1]
        if ctx.VAR() is not None:
            name = ctx.VAR().getText()
            if name not in self.bindings:
                raise NotImplementedError(
                    "Forward pattern references are not supported yet."
                )
            return self.bindings[name]
        return self.visit(ctx.getChild(0))

    def visitEdge_expr(self, ctx: GraphQueryParser.Edge_exprContext):
        return tuple(self.visit(expr) for expr in ctx.expr())

    def visitSet_expr(self, ctx: GraphQueryParser.Set_exprContext):
        return frozenset(self.visit(expr) for expr in ctx.expr())

    def visitAdd(self, ctx: GraphQueryParser.AddContext) -> None:
        graph = self.bindings[ctx.VAR().getText()]
        value = self.visit(ctx.expr())
        if ctx.getChild(1).getText() == "vertex":
            graph.add_node(value)
        else:
            source, label, target = value
            graph.add_edge(source, target, key=label, label=label)

    def visitRemove(self, ctx: GraphQueryParser.RemoveContext) -> None:
        graph = self.bindings[ctx.VAR().getText()]
        value = self.visit(ctx.expr())
        kind = ctx.getChild(1).getText()
        if kind == "edge":
            source, label, target = value
            graph.remove_edges_from([(source, target, label)])
        elif kind == "vertex":
            graph.remove_nodes_from([value])
        else:
            graph.remove_nodes_from(value)

    def visitRegexp(self, ctx: GraphQueryParser.RegexpContext):
        raise NotImplementedError("Compound path patterns are not supported yet.")

    def visitSelect(self, ctx: GraphQueryParser.SelectContext) -> QueryResult:
        names = [variable.getText() for variable in ctx.VAR()]
        returned, (target, source, graph_name) = names[:-3], names[-3:]
        graph = self.bindings[graph_name]
        vertices = set(graph)
        filters = {source: vertices, target: vertices}
        if any(name not in filters for name in returned):
            raise ValueError("Only query endpoints can be returned.")
        for vertex_filter in ctx.v_filter():
            name = vertex_filter.VAR().getText()
            if name not in (source, target):
                raise ValueError(f"Unknown endpoint '{name}' in vertex filter.")
            filters[name] = filters[name] & self.visit(vertex_filter.expr())

        starts, finals = filters[source], filters[target]
        pattern = self.visit(ctx.expr())
        if not starts or not finals:
            return set()

        pairs = ms_bfs_based_rpq(pattern, graph, starts, finals)
        if source == target:
            pairs = {(u, v) for u, v in pairs if u == v}
        # The course queries expect pairs in (source, target) order.
        if len(returned) == 2 and returned[0] != returned[1]:
            return pairs
        if returned[0] == source:
            values = {u for u, _ in pairs}
        else:
            values = {v for _, v in pairs}
        if len(returned) == 2:
            return {(v, v) for v in values}
        return values


def execute_tree(tree: GraphQueryParser.ProgContext) -> dict[str, QueryResult]:
    """Type-check a parsed program before executing its statements."""
    infer_types(tree)
    return _Interpreter().visit(tree)


def exec_program(program: str) -> dict[str, QueryResult]:
    """Return the results of direct select bindings."""
    tree, valid = program_to_tree(program)
    if not valid:
        raise SyntaxError("Invalid graph query syntax.")
    return execute_tree(tree)
