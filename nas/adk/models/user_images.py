"""Imágenes que adjunta la persona a su mensaje (p. ej. una captura pegada en el chat).

El historial del Runner solo guarda texto: este envoltorio añade las imágenes al mensaje del
turno en cada llamada al modelo. Si el modelo no ve imágenes (o el proveedor las rechaza), se
repite sin ellas y el modelo lo sabe, para que se lo diga a la persona en vez de inventar.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, ClassVar

from pydantic import PrivateAttr

from nas.adk.models.base_llm import BaseLlm, LlmRequest, LlmResponse, ModelCapabilities
from nas.adk.models.errors import LlmError

# Así rechazan los proveedores una imagen enviada a un modelo de solo texto.
_REJECTED_STATUS = frozenset({400, 404, 415, 422})


def blind_note(count: int) -> str:
    plural = "imágenes" if count > 1 else "una imagen"
    return (
        f"\n\n[La persona adjuntó {plural}, pero tu modelo no puede ver imágenes. Díselo y pídele que "
        "describa lo que muestran o que cambie a un modelo con visión.]"
    )


def sees_images(model: BaseLlm) -> bool:
    """Sin capacidades declaradas (OpenAI-compatibles) no se sabe: se intenta."""
    capabilities = model.get_capabilities()
    return capabilities is None or "image" in capabilities.input_modalities


class UserImages(BaseLlm):
    """Añade las imágenes adjuntas al mensaje de usuario del turno (``text``).

    Cada imagen es ``{"media_type": "image/png", "data": <base64>}``.
    """

    inner: BaseLlm
    text: str
    images: list[dict[str, str]]
    supports_streaming: ClassVar[bool] = True
    _blind: bool = PrivateAttr(default=False)

    def model_post_init(self, _context: Any) -> None:
        self.model = self.inner.model
        self._blind = not sees_images(self.inner)

    def get_capabilities(self) -> ModelCapabilities | None:
        return self.inner.get_capabilities()

    async def aclose(self) -> None:
        await self.inner.aclose()

    def _prepare(self, request: LlmRequest) -> tuple[LlmRequest, bool]:
        messages: list[dict[str, Any]] = list(request.messages)
        users = [i for i, m in enumerate(messages) if m.get("role") == "user" and not m.get("name")]
        # El mensaje de este turno; si algo lo reescribió, el último de la persona.
        exact = [i for i in users if messages[i].get("content") == self.text]
        target = exact[-1] if exact else (users[-1] if users else None)
        if target is None:
            return request, False
        message = messages[target]
        if self._blind:
            content = f"{message.get('content') or ''}{blind_note(len(self.images))}"
            messages[target] = {**message, "content": content}
        else:
            messages[target] = {**message, "images": [*(message.get("images") or []), *self.images]}
        return request.model_copy(update={"messages": messages}), not self._blind

    async def generate_content_async(self, request: LlmRequest) -> LlmResponse:
        prepared, sent = self._prepare(request)
        try:
            return await self.inner.generate_content_async(prepared)
        except LlmError as error:
            if not sent or error.status_code not in _REJECTED_STATUS:
                raise
        self._blind = True
        return await self.inner.generate_content_async(self._prepare(request)[0])

    async def generate_stream_async(self, request: LlmRequest) -> AsyncGenerator[LlmResponse, None]:
        prepared, sent = self._prepare(request)
        started = False
        try:
            async for chunk in self.inner.generate_stream_async(prepared):
                started = True
                yield chunk
            return
        except LlmError as error:
            if not sent or started or error.status_code not in _REJECTED_STATUS:
                raise
        self._blind = True
        async for chunk in self.inner.generate_stream_async(self._prepare(request)[0]):
            yield chunk
