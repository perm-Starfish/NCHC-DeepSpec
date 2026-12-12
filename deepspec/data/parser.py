import json
import re
import warnings
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ChatTemplate:
    assistant_header: str | None
    user_header: str | None
    system_prompt: str | None
    end_of_turn_token: str | None
    assistant_loss_prefix: str | None = None


class TemplateRegistry:
    def __init__(self):
        self._templates = {}

    def register(self, name, template):
        assert name not in self._templates, f"Chat template {name} already exists."
        self._templates[name] = template

    def get(self, name):
        return self._templates[name]


TEMPLATE_REGISTRY = TemplateRegistry()

TEMPLATE_REGISTRY.register(
    "qwen",
    ChatTemplate(
        assistant_header="<|im_start|>assistant\n",
        user_header="<|im_start|>user\n",
        system_prompt="You are a helpful assistant.",
        end_of_turn_token="<|im_end|>\n",
    ),
)

TEMPLATE_REGISTRY.register(
    "gemma4",
    ChatTemplate(
        assistant_header="<|turn>model\n",
        user_header="<|turn>user\n",
        system_prompt=None,
        end_of_turn_token="<turn|>\n",
        assistant_loss_prefix="<|channel>thought\n<channel|>",
    ),
)


def normalize_gemma_tool_calls(tool_calls):
    """Prepare OpenAI-style tool calls for the Gemma chat template."""
    if not isinstance(tool_calls, list):
        raise ValueError("Expected tool_calls to be a list.")

    normalized = []
    for call in tool_calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("Each tool call must contain a function object.")

        # Copy before editing so the original JSONL record stays intact.
        function = dict(call["function"])
        arguments = function.get("arguments")

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ValueError("Tool arguments contain invalid JSON.") from exc
            function["arguments"] = arguments

        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError("Gemma tool arguments must be a JSON object or null.")

        normalized.append({**call, "function": function})

    return normalized


def mask_gemma_tool_responses(tokenizer, input_ids, loss_mask):
    """Exclude external tool results, including their delimiters, from loss."""
    markers = ["<|tool_response>", "<tool_response|>"]
    marker_ids = tokenizer.convert_tokens_to_ids(markers)
    if tokenizer.convert_ids_to_tokens(marker_ids) != markers:
        raise ValueError("Tokenizer does not define the Gemma tool response delimiters.")

    start_id, end_id = marker_ids
    response_start = None

    for index, token_id in enumerate(input_ids.tolist()):
        if token_id == start_id and response_start is None:
            response_start = index
        elif token_id == end_id and response_start is not None:
            loss_mask[response_start:index + 1] = 0
            response_start = None

    # The final call may end at the opening delimiter while awaiting a result.
    # Right truncation can also cut a tool result before its closing delimiter.
    if response_start is not None:
        loss_mask[response_start:] = 0


class GeneralParser:
    def __init__(self, tokenizer, chat_template):
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.system_prompt = chat_template.system_prompt
        self.assistant_loss_prefix = chat_template.assistant_loss_prefix or ""
        self.assistant_message_separator = chat_template.assistant_header or ""
        self.assistant_pattern = (
            re.escape(self.assistant_message_separator)
            + r"([\s\S]*?(?:"
            + re.escape(chat_template.end_of_turn_token or "")
            + "|$))"
        )
        self.is_gemma4 = chat_template == TEMPLATE_REGISTRY.get("gemma4")

    def prepare_messages(self, conversation):
        if not conversation:
            raise ValueError("Expected a non-empty conversation.")

        messages = []
        if conversation[0]["role"] == "system":
            warnings.warn(
                "System prompt from the sample overrides the registered template.",
                stacklevel=2,
            )
            messages.append({"role": "system", "content": conversation[0]["content"]})
            conversation = conversation[1:]
        elif self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for idx, sentence in enumerate(conversation):
            role = sentence["role"]
            assert idx != 0 or role == "user", (
                f"Conversation must start with user, got {role}."
            )

            message = dict(sentence)
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, str):
                try:
                    message["tool_calls"] = json.loads(tool_calls)
                except json.JSONDecodeError as exc:
                    raise ValueError("tool_calls contains invalid JSON.") from exc

            messages.append(message)

        return messages

    def parse(self, conversation, max_length, tools=None):
        messages = self.prepare_messages(conversation)
        render_messages = self._prepare_render_messages(messages)
        conversation_text = render_chat_messages(
            self.tokenizer,
            render_messages,
            add_generation_prompt=False,
            tools=tools,
        )

        encoding = self.tokenizer(
            conversation_text,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        attention_mask = encoding.attention_mask[0]
        loss_mask = torch.zeros_like(input_ids, dtype=torch.long)

        for match in re.finditer(self.assistant_pattern, conversation_text, re.DOTALL):
            content_start_char = match.start(1)
            if self.assistant_loss_prefix and conversation_text.startswith(
                self.assistant_loss_prefix, content_start_char
            ):
                content_start_char += len(self.assistant_loss_prefix)

            content_end_char = match.end(1)
            prefix_ids = self.tokenizer.encode(
                conversation_text[:content_start_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            full_ids = self.tokenizer.encode(
                conversation_text[:content_end_char],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            start_token_idx = min(len(prefix_ids), len(input_ids))
            end_token_idx = min(len(full_ids), len(input_ids))
            if start_token_idx < end_token_idx:
                loss_mask[start_token_idx:end_token_idx] = 1

        # Gemma can render tool results inside a model turn. Remove those
        # spans after marking the assistant turns, keeping the calls trainable.
        if self.is_gemma4 and any(
            message.get("tool_calls") or message["role"] == "tool"
            for message in messages
        ):
            mask_gemma_tool_responses(self.tokenizer, input_ids, loss_mask)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
        }

    def _prepare_render_messages(self, messages):
        if not self.assistant_loss_prefix:
            return messages

        render_messages = []
        for message in messages:
            if message["role"] != "assistant":
                render_messages.append(message)
                continue

            render_message = dict(message)
            content = render_message.get("content")

            if self.is_gemma4 and render_message.get("tool_calls"):
                render_message["tool_calls"] = normalize_gemma_tool_calls(
                    render_message["tool_calls"]
                )
                # Pure tool calls in LiteLLM can omit content or set it to null.
                # Leave accompanying text intact when the assistant supplied it.
                if content is None:
                    render_message["content"] = ""
                render_messages.append(render_message)
                continue

            if not isinstance(content, str):
                raise ValueError(
                    "Expected text content for an assistant message without tool calls."
                )

            if not content.startswith(self.assistant_loss_prefix):
                render_message["content"] = self.assistant_loss_prefix + content
            render_messages.append(render_message)

        return render_messages


def render_chat_messages(
    tokenizer,
    messages,
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
    tools=None,
) -> str:
    chat_kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if enable_thinking is not None:
        chat_kwargs["enable_thinking"] = enable_thinking
    if tools:
        chat_kwargs["tools"] = tools

    return tokenizer.apply_chat_template(messages, **chat_kwargs)


def encode_chat_messages(
    tokenizer,
    messages,
    *,
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
    tools=None,
) -> torch.LongTensor:
    conversation_text = render_chat_messages(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
        tools=tools,
    )
    return tokenizer(
        conversation_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids


def preprocess_record(record, tokenizer, chat_template, max_length):
    from deepspec.data.gemma4_protocol import CompatibilityError, preprocess
    version = record.get("schema_version")
    if version not in (None, "1.0", "2.0"):
        raise CompatibilityError("unsupported_schema_version")
    if chat_template == "gemma4":
        return preprocess(record, tokenizer, max_length)
    if version == "2.0":
        raise CompatibilityError("unsupported_v2_target_template")
    try:
        template = TEMPLATE_REGISTRY.get(chat_template)
    except KeyError as exc:
        raise ValueError(f"Unknown chat template: {chat_template}") from exc

    if "conversations" not in record:
        raise ValueError("Expected `conversations` field for JSONL records.")

    parser = GeneralParser(tokenizer=tokenizer, chat_template=template)
    return parser.parse(
        record["conversations"],
        max_length=max_length,
        tools=record.get("tools"),
    )

def encode_litellm_eval_prompt(record, tokenizer, *, enable_thinking=False):
    """Encode history only; the final logged assistant response is withheld."""
    from deepspec.data.gemma4_protocol import CompatibilityError, evaluation_prompt
    if record.get("schema_version") == "2.0":
        return evaluation_prompt(record, tokenizer)
    if record.get("schema_version") not in (None, "1.0"):
        raise CompatibilityError("unsupported_schema_version")
    conversation = record.get("conversations")
    if not isinstance(conversation, list) or len(conversation) < 2:
        raise ValueError("Expected history and a final assistant response.")
    if not all(isinstance(message, dict) for message in conversation):
        raise ValueError("Expected conversation messages to be objects.")
    if conversation[-1].get("role") != "assistant":
        raise ValueError("Expected the held-out final message to be assistant.")
    history = conversation[:-1]
    if history[-1].get("role") not in ("user", "tool"):
        raise ValueError("Expected a user or tool message immediately before the held-out response.")
    parser = GeneralParser(tokenizer, TEMPLATE_REGISTRY.get("gemma4"))
    messages = parser.prepare_messages(history)
    return encode_chat_messages(
        tokenizer,
        parser._prepare_render_messages(messages),
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        tools=record.get("tools"),
    )
