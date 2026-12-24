#!/usr/bin/env python3
"""Test-lister recipe for Python test files: the ids of the tests in one
upstream file, one per line (`test_x`, `TestC::test_y`).

    tests.py <upstream path> < the file's bytes

`knork tests status` runs `[tools].tests` this way for a file recorded test
by test, to find the tests that have no line yet. The path is given for
tools that pick a parser by suffix; this one reads only stdin. A file that
does not parse lists nothing. Standard library only."""

import ast
import sys


def test_names(source: bytes) -> list[str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    names = []
    for node in tree.body:
        if isinstance(node, funcs) and node.name.startswith("test"):
            names.append(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            names += [f"{node.name}::{n.name}" for n in node.body if isinstance(n, funcs) and n.name.startswith("test")]
    return names


if __name__ == "__main__":
    for name in test_names(sys.stdin.buffer.read()):
        print(name)
