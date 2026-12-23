grammar GraphQuery;

// Some test inputs end with the text <EOF> before the actual end of input.
prog: stmt* END_MARKER? EOF;

stmt: bind | add | remove | declare;

declare: 'let' VAR 'is' 'graph';

bind: 'let' VAR '=' expr;

remove: 'remove' item=('vertex' | 'edge' | 'vertices') expr 'from' VAR;

add: 'add' item=('vertex' | 'edge') expr 'to' VAR;

expr: NUM | CHAR | VAR | edge_expr | set_expr | regexp | select;

set_expr: '[' expr (',' expr)* ']';

edge_expr: '(' expr ',' expr ',' expr ')';

regexp
    : CHAR
    | VAR
    | '(' regexp ')'
    | regexp '^' repetition_range
    | regexp operator='.' regexp
    | regexp operator='&' regexp
    | regexp operator='|' regexp
    ;

repetition_range: '[' NUM (dots='..' NUM?)? ']';

select
    : v_filter? v_filter? 'return' output+=VAR (',' output+=VAR)?
      'where' destination=VAR 'reachable' 'from' origin=VAR 'in' network=VAR 'by' expr
    ;

v_filter: 'for' VAR 'in' expr;

END_MARKER: '<EOF>';
VAR: [a-z] [a-z0-9]*;
NUM: '0' | [1-9] [0-9]*;
CHAR: '"' [a-z] '"';
WS: [ \t\r\n]+ -> skip;
