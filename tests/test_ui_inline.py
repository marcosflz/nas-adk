from __future__ import annotations


def test_inline_mode_puts_the_library_prompt_and_no_tool_rules() -> None:
    from nas.adk.ui import INLINE_UI_RULES, ui_instructions

    text = ui_instructions({"suggest_followups"}, spec="SPEC-TEXT", mode="inline")
    assert INLINE_UI_RULES.strip() in text and "SPEC-TEXT" in text
    assert "present_openui" not in text.split("suggest_followups")[0]
    assert ui_instructions(set(), spec=None, mode="inline") == ""
    # El recordatorio va después de la especificación, que es larga.
    assert text.index("Recuerda:") > text.index("SPEC-TEXT")
    assert "expresamente" in ui_instructions(set(), spec="S", mode="inline", requested=True)


def test_inline_programs_pass_through_as_text_when_present_openui_is_absent() -> None:
    from nas.adk.ui.textcalls import _TextCallFilter

    text = "Mira:\n```openui-lang\nroot = Col([t])\nt = Title(\"Hola\")\n```\n"
    live = _TextCallFilter(frozenset({"suggest_followups"}))
    assert live.feed(text) + live.flush() == text and live.calls == []
