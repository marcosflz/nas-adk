from nas.adk.tools.routine import ROUTINE_NO_UPDATE, ROUTINE_RULES, routine_no_update_tool


async def test_the_tool_reports_the_trimmed_reason() -> None:
    reasons: list[str] = []
    tool = routine_no_update_tool(reasons.append)
    assert tool.name == ROUTINE_NO_UPDATE and ROUTINE_NO_UPDATE in ROUTINE_RULES
    assert "no avisará" in str(await tool.run_async(reason="  sin cambios  "))
    assert reasons == ["sin cambios"]
