from dataclasses import dataclass
from itertools import product

from pyformlang.cfg import CFG, Production, Terminal, Variable
from pyformlang.rsa import Box, RecursiveAutomaton

from project.automata import regex_to_dfa
from project.generated.GraphQueryParser import GraphQueryParser
from project.generated.GraphQueryVisitor import GraphQueryVisitor
from project.grammar import cfg_to_rsm


@dataclass(frozen=True)
class Pattern:
    text: str
    recursive: bool = False


def _repeat(
    pattern: Pattern, bounds: GraphQueryParser.Repetition_rangeContext
) -> Pattern:
    low = int(bounds.NUM(0).getText())
    unit = f"({pattern.text})"
    parts = [unit] * low
    if bounds.NUM(1) is not None:
        high = int(bounds.NUM(1).getText())
        parts += [f"($|{unit})"] * (high - low)
    elif bounds.dots is not None:
        parts.append(f"{unit}*")
    return Pattern(" ".join(parts) or "$", pattern.recursive)


class PatternCompiler(GraphQueryVisitor):
    """Build regular expressions, using box labels for recursive references."""

    def __init__(self, references):
        self.references = references
        self.patterns = {}
        self.rules = {}
        self.guards = {}

    def visitExpr(self, ctx: GraphQueryParser.ExprContext) -> Pattern:
        if ctx.regexp() is not None:
            return self.visit(ctx.regexp())
        return self._atom(ctx)

    def _atom(self, ctx) -> Pattern:
        if ctx.CHAR() is not None:
            return Pattern(ctx.CHAR().getText()[1:-1])

        definition = self.references[ctx]
        if definition not in self.patterns:
            # A second visit while compiling this definition closes a cycle.
            label = f"N{definition.start.tokenIndex}"
            self.patterns[definition] = Pattern(label, recursive=True)
            body = self.visit(definition.expr())
            if body.recursive:
                self.rules[label] = body.text
            else:
                self.patterns[definition] = body
        return self.patterns[definition]

    def visitRegexp(self, ctx: GraphQueryParser.RegexpContext) -> Pattern:
        if ctx.CHAR() is not None or ctx.VAR() is not None:
            return self._atom(ctx)
        left = self.visit(ctx.regexp(0))
        if ctx.repetition_range() is not None:
            return _repeat(left, ctx.repetition_range())
        if ctx.regexp(1) is None:
            return left

        right = self.visit(ctx.regexp(1))
        operator = ctx.operator.text
        if operator == "&":
            if right.recursive:
                left, right = right, left
            guard = regex_to_dfa(right.text)
            if left.recursive:
                label = f"I{ctx.start.tokenIndex}_{ctx.stop.tokenIndex}"
                self.rules[label] = left.text
                self.guards[label] = guard
                return Pattern(label, recursive=True)
            return Pattern(str((regex_to_dfa(left.text) & guard).to_regex()))

        text = f"({left.text}) {operator} ({right.text})"
        return Pattern(text, left.recursive or right.recursive)

    def compile(
        self, expression: GraphQueryParser.ExprContext
    ) -> str | RecursiveAutomaton:
        pattern = self.visit(expression)
        if not pattern.recursive:
            return pattern.text

        boxes = set()
        for label, body in {**self.rules, "S": pattern.text}.items():
            boxes.add(Box(regex_to_dfa(body), label))
        rsm = RecursiveAutomaton(initial_label="S", boxes=boxes)
        if self.guards:
            return _apply_guards(rsm, self.guards)
        return rsm


def _split_checks(checks, guards, callee):
    """Split each regular path at the return from a recursive call."""
    states = [guards[name].states for name, _, _ in checks]
    for middle in product(*states):
        inside = []
        after = []
        for (name, start, end), state in zip(checks, middle):
            inside.append((name, start, state))
            after.append((name, state, end))

        if callee not in guards:
            yield inside, after
        else:
            dfa = guards[callee]
            for final in dfa.final_states:
                yield inside + [(callee, dfa.start_state, final)], after


def _apply_guards(rsm: RecursiveAutomaton, guards: dict) -> RecursiveAutomaton:
    """Track the regular side of each intersection through recursive calls."""
    rules = set()
    variables = {}
    pending = []

    def variable(label, state, checks):
        # Each check (DFA, p, q) requires the same word to take p to q.
        key = label, state, frozenset(checks)
        if key not in variables:
            variables[key] = Variable(f"V{len(variables)}")
            pending.append(key)
        return variables[key]

    transitions = {label: box.dfa.to_dict() for label, box in rsm.boxes.items()}
    start = variable(
        rsm.initial_label, rsm.boxes[rsm.initial_label].dfa.start_state, ()
    )
    while pending:
        label, state, checks = pending.pop()
        head = variables[label, state, checks]
        if state in rsm.boxes[label].dfa.final_states and all(
            p == q for _, p, q in checks
        ):
            rules.add(Production(head, []))

        for symbol, target in transitions[label].get(state, {}).items():
            if symbol not in rsm.boxes:
                advanced = []
                for name, p, q in checks:
                    targets = guards[name](p, symbol)
                    if not targets:
                        break
                    advanced.append((name, targets[0], q))
                else:
                    tail = variable(label, target, advanced)
                    rules.add(Production(head, [Terminal(symbol.value), tail]))
                continue

            entry = rsm.boxes[symbol].dfa.start_state
            for inside, after in _split_checks(checks, guards, symbol.value):
                call = variable(symbol, entry, inside)
                tail = variable(label, target, after)
                rules.add(Production(head, [call, tail]))

    return cfg_to_rsm(CFG(start_symbol=start, productions=rules))
