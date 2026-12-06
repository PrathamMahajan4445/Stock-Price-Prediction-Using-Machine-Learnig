import re

# ─────────────────────────────────────────────
# LEXER (Token Generator)
# ─────────────────────────────────────────────

TOKENS = [
    ('NUMBER',   r'\d+'),
    ('ASSIGN',   r'='),
    ('PLUS',     r'\+'),
    ('PRINT',    r'print'),
    ('ID',       r'[a-zA-Z_]\w*'),
    ('LPAREN',   r'\('),
    ('RPAREN',   r'\)'),
    ('NEWLINE',  r'\n'),
    ('SKIP',     r'[ \t]+'),
    ('MISMATCH', r'.'),
]

def lexer(code):
    tokens = []
    regex = '|'.join(f'(?P<{name}>{pattern})' for name, pattern in TOKENS)

    for match in re.finditer(regex, code):
        kind = match.lastgroup
        value = match.group()

        if kind == 'NUMBER':
            value = int(value)
        elif kind in ('SKIP', 'NEWLINE'):
            continue
        elif kind == 'MISMATCH':
            raise RuntimeError(f'Unexpected character: {value}')

        tokens.append((kind, value))

    return tokens


# ─────────────────────────────────────────────
# PARSER (Syntax Analyzer → AST)
# ─────────────────────────────────────────────

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def current(self):
        return self.tokens[self.pos]

    def eat(self, token_type):
        if self.current()[0] == token_type:
            self.pos += 1
        else:
            raise SyntaxError("Invalid Syntax")

    def parse(self):
        statements = []
        while self.pos < len(self.tokens):
            statements.append(self.statement())
        return statements

    def statement(self):
        token_type, value = self.current()

        if token_type == 'ID':
            var = value
            self.eat('ID')
            self.eat('ASSIGN')
            expr = self.expression()
            return ('ASSIGN', var, expr)

        elif token_type == 'PRINT':
            self.eat('PRINT')
            self.eat('LPAREN')
            expr = self.expression()
            self.eat('RPAREN')
            return ('PRINT', expr)

    def expression(self):
        left = self.term()
        if self.pos < len(self.tokens) and self.current()[0] == 'PLUS':
            self.eat('PLUS')
            right = self.term()
            return ('ADD', left, right)
        return left

    def term(self):
        token_type, value = self.current()

        if token_type == 'NUMBER':
            self.eat('NUMBER')
            return ('NUM', value)

        elif token_type == 'ID':
            self.eat('ID')
            return ('VAR', value)


# ─────────────────────────────────────────────
# INTERPRETER (Execution Engine)
# ─────────────────────────────────────────────

class Interpreter:
    def __init__(self):
        self.variables = {}

    def execute(self, ast):
        for node in ast:
            self.eval(node)

    def eval(self, node):
        node_type = node[0]

        if node_type == 'ASSIGN':
            _, var, expr = node
            self.variables[var] = self.eval(expr)

        elif node_type == 'PRINT':
            print(self.eval(node[1]))

        elif node_type == 'ADD':
            return self.eval(node[1]) + self.eval(node[2])

        elif node_type == 'NUM':
            return node[1]

        elif node_type == 'VAR':
            return self.variables.get(node[1], 0)


# ─────────────────────────────────────────────
# MAIN COMPILER DRIVER
# ─────────────────────────────────────────────

if __name__ == "__main__":
    code = """
x = 10
y = 20
print(x + y)
"""

    tokens = lexer(code)
    parser = Parser(tokens)
    ast = parser.parse()

    interpreter = Interpreter()
    interpreter.execute(ast)
