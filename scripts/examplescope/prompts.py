"""Prompt construction for model inference."""

from __future__ import annotations

import json


ZH_PROMPT = """请根据用户指令和输入文本，从候选项中选择应被抽取的项目。
{boundary_hint}
请只输出 JSON，不要输出其他内容：
{{
  "selected_items": []
}}

用户指令：
{instruction}

输入文本：
{input_text}

候选项：
{candidate_list}
"""

EN_PROMPT = """Select the items that should be extracted from the candidate list according to the user instruction and input text.
{boundary_hint}
Output JSON only. Do not include any extra text.
{{
  "selected_items": []
}}

User instruction:
{instruction}

Input text:
{input_text}

Candidate items:
{candidate_list}
"""


ZH_BOUNDARY_HINT = "注意区分“例如/比如/such as”等开放示例，以及“仅限于/only/limited to”等封闭限制。"
EN_BOUNDARY_HINT = 'Pay attention to the difference between illustrative examples such as "for example" and "such as", and exhaustive constraints such as "only" and "limited to".'


def build_prompt(sample: dict, enable_boundary_hint: bool = False, prompt_type: str | None = None) -> str:
    """Build a model prompt for a sample.

    The normal benchmark setting is enable_boundary_hint=False. In that mode,
    neither Chinese nor English prompts include boundary-rule hints.
    """
    if prompt_type is not None:
        enable_boundary_hint = prompt_type == "boundary_aware"

    language = sample["language"]
    if language == "zh":
        template = ZH_PROMPT
        boundary_hint = ZH_BOUNDARY_HINT if enable_boundary_hint else ""
    elif language == "en":
        template = EN_PROMPT
        boundary_hint = EN_BOUNDARY_HINT if enable_boundary_hint else ""
    else:
        raise ValueError(f"Unsupported language: {language}")

    return template.format(
        boundary_hint=boundary_hint,
        instruction=sample["instruction"],
        input_text=sample["input_text"],
        candidate_list=json.dumps(sample["candidates"], ensure_ascii=False),
    )
