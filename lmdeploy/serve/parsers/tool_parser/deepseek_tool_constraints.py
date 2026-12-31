# Copyright (c) OpenMMLab. All rights reserved.
"""Bind mandatory DeepSeek XML framing to the control IDs consumed by deepseek-
recipe."""
from __future__ import annotations

import json
import re
from functools import lru_cache

from lmdeploy.deepseek_v41_encoding import dsml_token, thinking_end_token, thinking_start_token

_RULE = re.compile(r'^(\w+) ::= ', re.MULTILINE)
_LEXEME = re.compile(r'"(?:\\.|[^"\\])*"|\[(?:\\.|[^\]\\])*\]|([A-Za-z_]\w*)')
_DSML = json.dumps(dsml_token)[1:-1]  # XGrammar escapes non-ASCII terminals in EBNF.


@lru_cache(maxsize=128)
def _xml_grammar(style: str, schema_json: str, token_ids: tuple[tuple[str, int], ...]) -> str:
    """Lower only object framing.

    Value productions may contain literal DSML examples.
    """
    import xgrammar as xgr
    from xgrammar.structural_tag import JSONSchemaFormat, StructuralTag

    fmt = JSONSchemaFormat(json_schema=json.loads(schema_json), style=style)
    ebnf = str(xgr.Grammar.from_structural_tag(StructuralTag(format=fmt)))
    parts = _RULE.split(ebnf)
    rules = dict(zip(parts[1::2], parts[2::2]))
    marker = f'Token({dict(token_ids)[dsml_token]})'
    # Generic objects split their opening and closing terminals across
    # productions. Follow only references outside parameter values.
    pending = ['root', 'xml_object', 'xml_object_properties']
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited or name not in rules:
            continue
        visited.add(name)
        in_value = False

        def convert(match):
            nonlocal in_value
            value = match[0]
            if match[1]:
                if not in_value:
                    pending.append(match[1])
            elif value.startswith(f'"</{_DSML}'):
                in_value = False
                return value.replace(_DSML, f'" {marker} "', 1)
            elif not in_value and value.startswith(f'"<{_DSML}'):
                return value.replace(_DSML, f'" {marker} "', 1)
            elif value in (r'"\" string=\"true\">"', r'"\" string=\"false\">"'):
                in_value = True
            return value

        rules[name] = _LEXEME.sub(convert, rules[name])
    if 'xml_string' in rules:
        excluded = ', '.join(str(i) for _, i in token_ids)
        rules['xml_string'] = f'(ExcludeToken({excluded}))*\n'
    return ''.join(f'{name} ::= {body}' for name, body in rules.items())


def constrain_token_id_boundaries(response_format: dict, backend) -> dict:
    """Keep the tool selection and schemas from XGrammar, reserving protocol
    IDs."""
    tokens = (thinking_start_token, thinking_end_token, dsml_token)
    ids = {tag: tid for tag in tokens if (tid := backend.token_to_id(tag)) is not None}
    if dsml_token not in ids:
        raise ValueError('DeepSeek tool grammar requires a dedicated DSML token')
    reserved = sorted(ids.values())

    def sequence(*elements):
        return dict(type='sequence', elements=list(elements))

    def framing(text):
        elements = []
        for i, part in enumerate(text.split(dsml_token)):
            if i:
                elements.append(dict(type='token', token=ids[dsml_token]))
            if part:
                elements.append(dict(type='const_string', value=part))
        return elements

    def convert(node):
        kind = node['type']
        if kind == 'sequence':
            return sequence(*(convert(child) for child in node['elements']))
        if kind == 'const_string':
            return sequence(*framing(node['value']))
        if kind == 'tag':
            if node['end'] == thinking_end_token:
                if thinking_end_token not in ids or node['begin']:
                    raise ValueError('Unsupported DeepSeek reasoning boundary')
                return sequence(dict(type='any_tokens', exclude_tokens=reserved),
                                dict(type='token', token=ids[thinking_end_token]))
            return sequence(*framing(node['begin']), convert(node['content']), *framing(node['end']))
        if kind == 'tags_with_separator':
            # A converted tag is a sequence, so lower the surrounding repetition too.
            call = dict(type='or', elements=[convert(tag) for tag in node['tags']])
            if not node['at_least_one']:
                raise ValueError('Expected mandatory DeepSeek calls')
            if node['stop_after_first']:
                return call
            return sequence(call, dict(type='star', content=sequence(*framing(node['separator']), call)))
        if kind == 'json_schema' and node['style'] in ('deepseek_v4_1_xml', 'deepseek_xml'):
            schema = json.dumps(node['json_schema'], ensure_ascii=False, separators=(',', ':'))
            return dict(type='grammar', grammar=_xml_grammar(node['style'], schema, tuple(ids.items())))
        raise ValueError(f'Unsupported DeepSeek mandatory tool grammar node: {kind}')

    return {**response_format, 'format': convert(response_format['format']), '_token_id_only': reserved}
