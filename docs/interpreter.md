# Graph query interpreter

A query finds paths whose edge labels match the expression after `by`.
In `u reachable from v`, the path starts at `v` and ends at `u`.

```python
from project.interpreter import exec_program

program = """
    let g is graph
    add edge (1, "a", 2) to g
    add edge (2, "b", 3) to g

    let p = "a" . "b"
    let ends = for v in [1] return u where u reachable from v in g by p
    let paths = return u,v where u reachable from v in g by p
"""

assert exec_program(program) == {"ends": {3}, "paths": {(1, 3)}}
```

Only assignments with a query on the right appear in the result. A single
return variable gives a set of vertices. For two distinct variables, the
interpreter returns pairs in `(source, target)` order, as in the course tests.

## Checking and running a program

| Input | Check types only | Check types and execute |
| --- | --- | --- |
| Source string | `typing_program(program)` returns a boolean | `exec_program(program)` returns the results |
| Valid ANTLR tree | `infer_types(tree)` returns the final type of each name | `execute_tree(tree)` returns the results |

Use [`program_to_tree(program)`](../project/parser.py) to get the tree and a
syntax validity flag. Pass the tree to `infer_types` or `execute_tree` only
when the flag is true.

The [type checker](../project/type_inference.py) runs before the first graph
update. For example, a vertex filter requires a set of integers. On a type
error, `infer_types` raises `TypeInferenceError` with a line and column.
Each reference points to a specific definition, so redefining a name leaves
earlier patterns intact. Path rules can refer to each other recursively.

The [interpreter](../project/interpreter.py) runs statements in order. Each
query sees the graph at that point. Filters restrict the endpoints, so vertex
2 in the example can still be an intermediate vertex. A vertex mentioned only
in a filter counts as isolated for that query and can match an empty path.

## Choosing the search algorithm

The [pattern compiler](../project/path_patterns.py) selects the representation
when a query runs. Both algorithms can limit the search to the specified starts.

- **Regular patterns** use [MS-BFS](../project/ms_bfs_rpq.py). It tracks
  reachability separately for each start, which gives the requested pairs
  without computing the full transitive closure of the product graph.
- **Recursive patterns** use [GLL](../project/gll_cfpq.py). It reads the
  recursive state machine (RSM) directly and shares results when several
  calls enter the same rule at the same vertex.

For `p & q`, both patterns must accept the same sequence of labels. Two
different paths between the same endpoints would not establish this.
The type checker rejects intersections of two recursive patterns.
