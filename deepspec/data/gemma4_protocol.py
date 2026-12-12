"""Fail-closed, provenance-instrumented Gemma 4 protocol (no model inference).

The native template is never changed on disk. Instrumentation emits audit-only
sentinels at known template operations, removes them before tokenization, and
requires byte equality with a separate native render on EVERY accepted record.
"""
import copy
import hashlib
import json
import re
from functools import lru_cache

import torch

PARSER_VERSION = "gemma4-provenance-v2.3"
SENTINEL = "\ue000DSV2:"
TAG = re.compile(re.escape(SENTINEL) + r"([A-Z]+):(\d+)\ue001")


class CompatibilityError(ValueError):
    """Only constant reason codes: safe for private-data audit logs."""


def fail(reason):
    raise CompatibilityError(reason)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def mark(kind, index="loop.index0"):
    return "{{- '" + SENTINEL + kind + ":' ~ " + index + " ~ '\ue001' -}}"


@lru_cache(maxsize=4)
def instrument(template):
    def replace(old, new):
        nonlocal template
        if template.count(old) != 1:
            fail("unsupported_native_template")
        template = template.replace(old, new)
    anchor = "{#- Render reasoning/reasoning_content as thinking channel -#}"
    replace(anchor, mark("A") + anchor)
    anchor = "{#- Track previous non-tool role for next iteration (avoids O(n) backward scan) -#}"
    replace(anchor, mark("B") + anchor)
    # This macro is called for external responses, never generated calls.
    anchor = "{{- '<|tool_response>' -}}"
    if template.count(anchor) != 2:
        fail("unsupported_native_template")
    template = template.replace(anchor, mark("X", "0") + anchor, 1)
    anchor = "{{- '<tool_response|>' -}}"
    replace(anchor, anchor + mark("Y", "0"))
    anchor = "{{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}"
    replace(anchor, "{{- '<|channel>thought\\n' + thinking_text -}}" + mark("C") + "{{- '\\n<channel|>' -}}" + mark("D"))
    # Mark only message endings, not the system-block closing token.
    anchor = "{%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}"
    replace(anchor, mark("E") + anchor)
    return template


def normalize_snapshot(message):
    m = copy.deepcopy(message)
    # Converter makes missing assistant content explicit; source snapshot still
    # retains the absent/null distinction and is never modified in place.
    if m.get('role') == 'assistant':
        m.setdefault('content', None)
    if m.get("role") == "syetem":
        m["role"] = "system"
    c = m.get("content")
    if isinstance(c, list):
        if any(not isinstance(p, dict) or set(p) != {"type", "text"} or p["type"] != "text" or not isinstance(p["text"], str) for p in c):
            fail("unsupported_content_parts")
        m["content"] = "".join(p["text"] for p in c)
    for call in m.get("tool_calls") or []:
        f = call.get("function", {})
        if isinstance(f.get("arguments"), str):
            try:
                f["arguments"] = json.loads(f["arguments"])
            except (ValueError, TypeError):
                fail("invalid_tool_arguments")
    return m


def prepare(record, tokenizer):
    from deepspec.data.gemma4_tools import validate_tools, validate_arguments, valid_name
    adaptations = set()
    version = record.get("schema_version")
    if version not in (None, "1.0", "2.0"):
        fail("unsupported_schema_version")
    messages = copy.deepcopy(record.get("conversations"))
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        fail("invalid_conversations")
    final = record.get("final_response_index", len(messages) - 1)
    if type(final) is not int or final != len(messages) - 1 or final < 1 or messages[final].get("role") != "assistant":
        fail("invalid_final_response_index")
    metadata = record.get("generation_metadata", {})
    if version == "2.0":
        original = metadata.get("source_request_messages")
        response = metadata.get("source_response_message")
        if not isinstance(original, list) or not isinstance(response, dict) or len(original) != final:
            fail("invalid_source_snapshots")
        if [normalize_snapshot(m) for m in original + [response]] != messages:
            fail("source_snapshot_mismatch")
        if metadata.get("append_synthetic_ending") is not False or metadata.get("partial_generation") != (record.get("finish_reason") == "length"):
            fail("invalid_partial_metadata")
    # Check EVERY record, including all tool definitions and provider fields.
    markers = tuple(t for t in tokenizer.all_special_tokens if t)
    for text in strings([messages, record.get("tools", []), metadata]):
        if SENTINEL in text or any(t in text for t in markers):
            fail("literal_special_token_unrepresentable")
    settings = metadata.get("request_settings", {})
    nested = settings.get("chat_template_kwargs") or {}
    if not isinstance(nested, dict):
        fail("invalid_template_settings")
    def setting(key):
        values = [s[key] for s in (settings, nested) if key in s]
        if any(type(v) is not bool for v in values) or len(set(values)) > 1:
            fail("conflicting_" + key)
        return values[0] if values else None
    thinking = setting("enable_thinking")
    source = record.get("source_enable_thinking")
    if record.get("source_thinking_conflict") or (source is not None and type(source) is not bool) or (source is not None and thinking is not None and source != thinking):
        fail("conflicting_enable_thinking")
    thinking = source if source is not None else thinking
    # Match native default, independently of the logged response or prefix fit.
    if thinking is None:
        thinking = False
        if version == '2.0': adaptations.add('thinking:native_default_false')
    continuation = setting("continue_final_message")
    generation = setting("add_generation_prompt")
    mode = record.get("generation_mode", "standard_generation")
    if mode not in ("standard_generation", "explicit_assistant_prefill", "implicit_assistant_continuation"):
        fail("unsupported_generation_mode")
    if mode == "explicit_assistant_prefill":
        if continuation is not True or generation is True or messages[final - 1].get("role") != "assistant":
            fail("conflicting_continuation_settings")
    elif continuation is True or (mode == "implicit_assistant_continuation" and messages[final - 1].get("role") != "assistant"):
        fail("conflicting_continuation_settings")
    if (mode == 'standard_generation' and generation is False) or (mode == 'implicit_assistant_continuation' and generation is True):
        fail('conflicting_generation_prompt_setting')
    pending, seen = {}, set()
    validate_tools(record.get('tools') or [], fail, adaptations)
    # Merge only leading system messages of equal priority. Preserve every source
    # string, in order, with a documented paragraph boundary in the render copy.
    leading = 0
    while leading < len(messages) and messages[leading].get('role') == 'system':
        leading += 1
    if leading > 1:
        if any(set(m) - {'role','content'} or not isinstance(m.get('content'),str) for m in messages[:leading]):
            fail('unsupported_system_stack_fields')
        merged = '\n\n'.join(m['content'] for m in messages[:leading])
        messages = [dict(role='system',content=merged)] + messages[leading:]
        final -= leading - 1
        adaptations.add('leading_system_merge:ordered_double_newline')
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    allowed = {"role", "content", "reasoning", "reasoning_content", "provider_specific_fields", "tool_calls", "tool_call_id", "name"}
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            fail("unsupported_role")
        # Do not silently render arbitrary roles unsupported by Gemma protocol.
        if role in ("system", "developer") and i != 0:
            fail("noninitial_instruction_unrepresentable")
        if i == (1 if messages[0].get("role") in ("system", "developer") else 0) and role != "user":
            fail("nonstandard_history_start")
        if any(v not in (None, "", [], {}) for k, v in m.items() if k not in allowed):
            fail("unsupported_message_fields")
        if role != 'tool' and (m.get('name') or m.get('tool_call_id')):
            fail('non_tool_name_or_link_omitted_by_native')
        c = m.get("content")
        if not isinstance(c, str) and not (c is None and role == "assistant"):
            fail("unsupported_content")
        provider = m.get("provider_specific_fields") or {}
        if not isinstance(provider, dict) or any(v not in (None, "", [], {}) for k, v in provider.items() if k not in ("reasoning", "reasoning_content")):
            fail("unsupported_provider_fields")
        reasoning = [d[k] for d in (m, provider) for k in ("reasoning", "reasoning_content") if d.get(k) not in (None, "")]
        if any(not isinstance(x, str) for x in reasoning) or len(set(reasoning)) > 1:
            fail("conflicting_reasoning")
        if reasoning:
            if role != "assistant":
                fail("reasoning_on_nonassistant")
            if i <= last_user and not m.get("tool_calls"):
                fail("historical_reasoning_omitted_by_native")
            m["reasoning"] = reasoning[0]
            m.pop("reasoning_content", None)
        calls = m.get("tool_calls") or []
        if calls and role != "assistant":
            fail("tool_calls_on_nonassistant")
        if pending and role != "tool":
            fail("unresolved_history_tool_calls")
        if role == "tool":
            key = m.get("tool_call_id")
            if key not in pending or (m.get("name") and m["name"] != pending[key]):
                fail("unmatched_tool_result")
            del pending[key]
        for tc in calls:
            f = tc.get("function", {})
            if set(tc) - {'id','type','function'} or set(f) - {'name','arguments'}:
                fail('unsupported_tool_call_fields')
            if tc.get("type", "function") != "function" or not valid_name(f.get("name")):
                fail("invalid_tool_call")
            if f.get("arguments") is None:
                fail("native_null_arguments_lose_distinction")
            if isinstance(f["arguments"], str) and version != "2.0":
                f["arguments"] = json.loads(f["arguments"])
            if not isinstance(f["arguments"], dict):
                fail("invalid_tool_arguments")
            validate_arguments(f["arguments"], fail)
            key = tc.get("id")
            if not isinstance(key, str) or not key or key in seen:
                fail("invalid_tool_call_id")
            seen.add(key)
            pending[key] = f["name"]
        if calls and c and i != final:
            if c.strip():
                # Native forward-scan puts results BEFORE this pre-call text.
                # Do not teach pre-call text conditioned on future external data.
                fail("historical_tool_text_causal_reordering")
            adaptations.add('historical_tool_text:native_whitespace_trim')
    if record.get("finish_reason", "stop") not in ("stop", "tool_calls", "length"):
        fail("unsupported_finish_reason")
    if not any(messages[final].get(k) for k in ('content','reasoning','tool_calls')):
        fail('empty_final_generation')
    return messages, final, mode, thinking, sorted(adaptations)


def render_record(record, tokenizer):
    messages, final, mode, thinking, adaptations = prepare(record, tokenizer)
    kwargs = dict(tools=record.get("tools") or None, enable_thinking=thinking, preserve_thinking=True, add_generation_prompt=False)
    native = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    decorated = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=instrument(tokenizer.get_chat_template()), **kwargs)
    pieces, events, pos, cursor = [], [], 0, 0
    for match in TAG.finditer(decorated):
        part = decorated[cursor:match.start()]
        pieces.append(part)
        pos += len(part)
        events.append((match[1], int(match[2]), pos))
        cursor = match.end()
    pieces.append(decorated[cursor:])
    if "".join(pieces) != native:
        fail("instrumentation_text_mismatch")
    offset = int(messages[0]["role"] in ("system", "developer"))
    starts, ends, endings, closes, external = {}, {}, {}, {}, []
    x = None
    for kind, idx, pos in events:
        idx += offset
        if kind == "A": starts[idx] = pos
        elif kind == "B": ends[idx] = pos
        elif kind == "E": endings[idx] = pos
        elif kind == "C": closes[idx] = pos
        elif kind == "X": x = pos
        elif kind == "Y":
            if x is None: fail("invalid_external_instrumentation")
            external.append((x, pos)); x = None
    if final not in starts or x is not None:
        fail("missing_message_provenance")
    text = native
    if record.get("finish_reason") == "length":
        cut = endings[final]
        if not messages[final].get("content") and not messages[final].get("tool_calls") and final in closes:
            cut = closes[final]
        text = native[:cut]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if tokenizer(native, add_special_tokens=False)["input_ids"] != tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)["input_ids"]:
        fail("native_token_mismatch")
    intervals = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or (mode == "explicit_assistant_prefill" and i == final - 1):
            continue
        if not (m.get("content") or m.get("reasoning") or m.get("tool_calls")):
            continue
        intervals.append((starts[i], min(ends[i], len(text))))
    mask = [int(b > a and any(s <= a and b <= e for s, e in intervals) and not any(a < e and b > s for s, e in external)) for a, b in offsets]
    if any(a < 0 or b < a or b > len(text) for a, b in offsets):
        fail("invalid_token_offsets")
    # Construct prompt solely from request history and explicit request settings.
    # Ordinary inference need not reproduce the logged response's render prefix.
    eval_reason, strict_reason, prompt_ids = None, None, None
    try:
        prompt_kwargs = dict(kwargs)
        prompt_kwargs['add_generation_prompt'] = mode == 'standard_generation'
        if mode != 'standard_generation':
            prompt_kwargs['continue_final_message'] = True
        history = messages[:final]
        if mode == 'standard_generation' and history[-1]['role'] not in ('user','tool'):
            fail('native_history_prompt_incompatible')
        prompt = tokenizer.apply_chat_template(history, tokenize=False, **prompt_kwargs)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        native_prompt_ids = tokenizer.apply_chat_template(history, tokenize=True, **prompt_kwargs)['input_ids']
        if prompt_ids != native_prompt_ids: fail('native_prompt_token_mismatch')
        if prompt != text[:starts[final]]:
            strict_reason = 'evaluation_character_prefix_mismatch'
        elif ids[:len(prompt_ids)] != prompt_ids or any(a < len(prompt) < b for a,b in offsets):
            strict_reason = 'evaluation_token_prefix_mismatch'
        if mode != 'standard_generation' and strict_reason: fail(strict_reason)
        if strict_reason: adaptations.append('evaluation:native_inference_prefix_differs')
    except CompatibilityError as exc:
        eval_reason = str(exc); prompt_ids = None
    except Exception:
        eval_reason = 'native_continuation_unsupported'; prompt_ids = None
    if mode == 'explicit_assistant_prefill' and eval_reason:
        fail(eval_reason)
    return dict(input_ids=ids, loss_mask=mask, rendered_text=text, generation_start=starts[final], external_spans=external,
                offsets=offsets, prompt_ids=prompt_ids, evaluation_reason=eval_reason,
                strict_prefix_reason=strict_reason, adaptation_flags=adaptations,
                invariants={"native_text_equal": True, "native_ids_equal": True, "offset_bounds": True, "provenance_mask": True})


def preprocess(record, tokenizer, max_length):
    result = render_record(record, tokenizer)
    if '_expected_training_hash' in record:
        import struct
        ids=result['input_ids']
        if hashlib.sha256(struct.pack('<'+'I'*len(ids),*ids)).hexdigest()!=record['_expected_training_hash']:
            fail('stale_training_manifest')
    ids = torch.tensor(result["input_ids"][:max_length], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "loss_mask": torch.tensor(result["loss_mask"][:max_length], dtype=torch.long)}


def evaluation_prompt(record, tokenizer):
    result = render_record(record, tokenizer)
    if result["evaluation_reason"]:
        fail(result["evaluation_reason"])
    return torch.tensor([result["prompt_ids"]], dtype=torch.long)
