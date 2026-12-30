# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The notices that begin and end a hyperstack build carry one operation key.

The key is what lets a window replace "Saving Hyperstacks" with how it
ended; two spellings leave the first on screen after the work has finished.
"""

import ast

from tests.ast_seams import parse_module


class TestBothEndsNameTheSameOperation:
    def test_start_and_outcome_share_one_key_owner(self):
        """The two ends deriving the key separately is how they drift apart.

        Walks the AST rather than the text, so a reformatted or line-wrapped
        call still counts and a mention inside a comment does not.
        """
        tree = parse_module('src/_lumascope/modules/stack_builder.py')
        (boundary,) = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == 'build_hyperstacks_for_run'
        ]
        # The key is read once, from the one derivation
        # (``protocol_post_processor.operation_key``).
        key_names = {
            target.id
            for node in ast.walk(boundary)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == 'operation_key'
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        from_the_derivation = 0
        hand_spelled = []
        for node in ast.walk(boundary):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != 'operation_key':
                    continue
                value = keyword.value
                if isinstance(value, ast.Name) and value.id in key_names:
                    from_the_derivation += 1
                else:
                    hand_spelled.append(node.lineno)

        assert not hand_spelled, (
            f'operation_key spelled by hand at line(s) {hand_spelled}. Both ends '
            'must take it from the one derivation, or the outcome notice stops '
            'matching the start notice and opens a second popup instead.'
        )
        assert from_the_derivation == 3, (
            f'expected the start, completion and failure notices to carry the '
            f'key; found {from_the_derivation}. The failure path is the one that '
            'gets forgotten, and no sim run reaches it.'
        )
