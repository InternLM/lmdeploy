# Copyright (c) OpenMMLab. All rights reserved.
"""Bind Qwen's mandatory tool grammar to the active parser boundaries."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def constrain_token_id_boundaries(response_format: dict[str, Any],
                                  controls: Mapping[int, str]) -> dict[str, Any]:
    """Replace protocol framing while leaving parameter schemas untouched.

    Boundary IDs select protocol transitions. Ordinary-token spellings remain text, including in schema const/enum
    values.
    """
    ids = {tag: token_id for token_id, tag in controls.items()}
    open_tag, close_tag = '<tool_call>', '</tool_call>'

    def token(tag: str) -> dict[str, Any]:
        return dict(type='token', token=ids[tag])

    def sequence(*elements: dict[str, Any]) -> dict[str, Any]:
        return dict(type='sequence', elements=list(elements))

    def convert(node: dict[str, Any]) -> dict[str, Any]:
        kind = node['type']
        if kind == 'sequence':
            return {**node, 'elements': [convert(element) for element in node['elements']]}
        if kind == 'tag':
            begin, end = node['begin'], node['end']
            if isinstance(begin, str) and begin.startswith(open_tag):
                if not isinstance(end, str) or not end.endswith(close_tag):
                    raise ValueError('Unsupported Qwen tool-call framing')
                return dict(
                    type='tag', begin=token(open_tag), end=token(close_tag),
                    content=sequence(
                        dict(type='const_string', value=begin[len(open_tag):]),
                        node['content'],
                        dict(type='const_string', value=end[:-len(close_tag)])))
            if end == '</think>' and end in ids:
                return dict(
                    type='tag', begin=token(begin) if begin in ids else begin, end=token(end),
                    content=dict(type='any_tokens', exclude_tokens=list(controls)))
            raise ValueError('Unsupported Qwen mandatory-tool tag')
        if kind == 'triggered_tags':
            # Reserved IDs cannot match AnyText, so only the atomic tool opener
            # can enter a call. Keep text before/between calls and the original
            # minimum-call/stop-after-first policy.
            text = dict(type='any_text', excludes=[tag for tag in node.get('excludes', []) if tag not in ids])
            call: dict[str, Any] = dict(type='or', elements=[convert(tag) for tag in node['tags']])
            if node.get('stop_after_first', False):
                if not node.get('at_least_one', False):
                    call = dict(type='optional', content=call)
                return sequence(text, call)
            tail = dict(type='star', content=sequence(call, text))
            return sequence(text, call, text, tail) if node.get('at_least_one', False) else sequence(text, tail)
        # In particular, do not recurse into JSON schemas: a string value may
        # contain the same spellings as the framing we are converting.
        return node

    return {
        **response_format,
        'format': convert(response_format['format']),
        '_token_id_only': sorted(set(response_format.get('_token_id_only', ())) | set(controls)),
    }
