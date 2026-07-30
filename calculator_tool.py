from __future__ import annotations
import ast
import math
import operator
from typing import Any, Dict, Union
from loguru import logger
# Allowed operators
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.FloorDiv: operator.floordiv,
}

# Allowed math functions
_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "pow": math.pow,
    "hypot": math.hypot,
    "degrees": math.degrees,
    "radians": math.radians,
}


class _SafeEvaluator(ast.NodeVisitor):
    """AST-based safe expression evaluator."""

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    def visit_Num(self, node: Any) -> Any:  # Python < 3.8 compat
        return node.n

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in _FUNCTIONS:
            return _FUNCTIONS[node.id]
        raise ValueError(f"Unknown name: {node.id}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return op(left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_Call(self, node: ast.Call) -> Any:
        func = self.visit(node.func)
        if not callable(func):
            raise ValueError(f"Not callable: {func}")
        args = [self.visit(arg) for arg in node.args]
        return func(*args)

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def calculate(expression: str) -> Dict[str, Any]:
    """
    Safely evaluate a mathematical expression string.

    Args:
        expression: e.g. "2 + 2", "sqrt(144)", "sin(pi/2)"

    Returns:
        dict with keys: expression, result, formatted_result, error
    """
    expression = expression.strip()

    # Pre-process: replace ^ with ** for power (common user habit)
    expression = expression.replace("^", "**")

    try:
        tree = ast.parse(expression, mode="eval")
        evaluator = _SafeEvaluator()
        result = evaluator.visit(tree)

        # Format result
        if isinstance(result, float):
            if result == int(result) and not math.isinf(result):
                formatted = str(int(result))
            else:
                formatted = f"{result:.10g}"
        else:
            formatted = str(result)

        logger.info(f"Calculator: {expression} = {formatted}")
        return {
            "expression": expression,
            "result": result,
            "formatted_result": formatted,
            "error": None,
        }

    except ZeroDivisionError:
        return {
            "expression": expression,
            "result": None,
            "formatted_result": "Error: Division by zero",
            "error": "Division by zero",
        }
    except ValueError as e:
        return {
            "expression": expression,
            "result": None,
            "formatted_result": f"Error: {e}",
            "error": str(e),
        }
    except Exception as e:
        logger.error(f"Calculator error for '{expression}': {e}")
        return {
            "expression": expression,
            "result": None,
            "formatted_result": f"Error evaluating expression: {e}",
            "error": str(e),
        }


def format_calculator_result(result: Dict[str, Any]) -> str:
    """Format calculator result as a human-readable string."""
    if result["error"]:
        return f"❌ Cannot calculate `{result['expression']}`: {result['error']}"
    return f"🧮 `{result['expression']}` = **{result['formatted_result']}**"
