"""Prompt construction for grounded reply generation."""

WORD_LIMITS = {
    "short": "40-60 words",
    "medium": "80-120 words",
    "long": "150-200 words",
}


def _word_limit(length):
    return WORD_LIMITS.get(length, WORD_LIMITS["medium"])


def _examples_block(examples):
    if not examples:
        return ""

    blocks = []
    for i, ex in enumerate(examples, start=1):
        blocks.append(
            f"Example {i} (tone: {ex['tone']}):\n"
            f"Incoming Email: {ex['incoming_email']}\n"
            f"Reply: {ex['ideal_reply']}"
        )

    return (
        "Below are past email/reply pairs from this organization, provided "
        "ONLY as style and structure guidance.\n"
        "Do NOT copy them verbatim, and do NOT reuse any specific fact, "
        "number, name, date, or commitment from them unless it also appears "
        "in the new incoming email below.\n\n"
        + "\n\n".join(blocks)
        + "\n\n---\n\n"
    )


def build_generation_prompt(email, tone, length, additional_instruction, examples=None):
    email = email.strip()
    additional_instruction = (additional_instruction or "").strip()

    return f"""{_examples_block(examples)}Now reply to the email below.

Tone: {tone}
Extra instructions: {additional_instruction or "None"}

Requirements:

- Reply only
- Professional and natural
- Answer all questions
- Don't invent facts
- Ask for clarification if needed
- Keep the reply around {_word_limit(length)}

Email:
{email}
"""
