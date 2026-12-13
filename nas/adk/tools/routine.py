"""Rutinas silenciosas: una ejecución desatendida sin novedades no avisa a nadie."""

from __future__ import annotations

from collections.abc import Callable

from nas.adk.tools.function_tool import FunctionTool

ROUTINE_NO_UPDATE = "routine_no_update"

ROUTINE_RULES = (
    "Esta ejecución la ha lanzado una rutina o un disparador: nadie espera la respuesta en directo. "
    f"Si al revisar no hay nada nuevo ni relevante que contar, llama a `{ROUTINE_NO_UPDATE}` con el "
    "motivo y termina con una sola frase breve: así no se avisa a tu operador. Si hay algo que "
    "merezca su atención (un cambio, un resultado, un error o algo que necesites de él), no la "
    "llames y responde con normalidad."
)


def routine_no_update_tool(on_quiet: Callable[[str], None]) -> FunctionTool:
    """Herramienta ``routine_no_update``; ``on_quiet`` recibe el motivo y el host decide no avisar."""

    async def routine_no_update(reason: str) -> str:
        """Indica que esta ejecución de rutina no tiene novedades: termina sin avisar al operador.

        Args:
            reason: por qué no hay nada que contar (p. ej. «el precio no ha cambiado»).
        """
        on_quiet(reason.strip()[:300])
        return "Anotado: esta ejecución no avisará. Termina con una frase breve que lo resuma."

    return FunctionTool(routine_no_update)
