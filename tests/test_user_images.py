from typing import Any, ClassVar

from nas.adk.models.anthropic import to_anthropic_messages
from nas.adk.models.base_llm import BaseLlm, LlmRequest, LlmResponse, ModelCapabilities
from nas.adk.models.errors import LlmError
from nas.adk.models.openai_compat import responses_input
from nas.adk.models.user_images import UserImages

IMAGE = {"media_type": "image/png", "data": "iVBORw0KGgo="}


def test_anthropic_user_messages_carry_their_images():
    _, messages = to_anthropic_messages([{"role": "user", "content": "¿Qué ves?", "images": [IMAGE]}])
    blocks = messages[0]["content"]
    assert blocks[0] == {"type": "text", "text": "¿Qué ves?"}
    assert blocks[1]["type"] == "image" and blocks[1]["source"]["data"] == IMAGE["data"]


def test_responses_user_messages_carry_their_images():
    items = responses_input([{"role": "user", "content": "¿Qué ves?", "images": [IMAGE]}])
    assert items[0] == {"role": "user", "content": "¿Qué ves?"}
    assert items[1]["content"][0]["type"] == "input_image"
    assert items[1]["content"][0]["image_url"].startswith("data:image/png;base64,")


class Recorder(BaseLlm):
    capabilities: ClassVar[ModelCapabilities | None] = None
    modalities: tuple[str, ...] | None = ("text", "image")
    reject_images: bool = False
    seen: list[list[dict[str, Any]]] = []

    def get_capabilities(self) -> ModelCapabilities | None:
        return None if self.modalities is None else ModelCapabilities(input_modalities=self.modalities)

    async def generate_content_async(self, request: LlmRequest) -> LlmResponse:
        self.seen.append(request.messages)
        if self.reject_images and any(m.get("images") for m in request.messages):
            raise LlmError("no images", status_code=400)
        return LlmResponse(content="ok")


def request(text: str) -> LlmRequest:
    return LlmRequest(messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "antes"}, {"role": "user", "content": text}])


async def test_the_images_go_with_this_turns_message_only():
    inner = Recorder(model="m", seen=[])
    model = UserImages(inner=inner, text="¿Qué ves?", images=[IMAGE])
    await model.generate_content_async(request("¿Qué ves?"))
    sent = inner.seen[-1]
    assert "images" not in sent[1]
    assert sent[2]["images"] == [{"media_type": "image/png", "data": IMAGE["data"]}]


async def test_a_text_only_model_is_told_it_cannot_see_them():
    inner = Recorder(model="m", modalities=("text",), seen=[])
    model = UserImages(inner=inner, text="¿Qué ves?", images=[IMAGE])
    await model.generate_content_async(request("¿Qué ves?"))
    sent = inner.seen[-1][2]
    assert "images" not in sent and "no puede ver imágenes" in sent["content"]


async def test_if_the_provider_rejects_images_it_retries_without_them():
    inner = Recorder(model="m", modalities=None, reject_images=True, seen=[])
    model = UserImages(inner=inner, text="¿Qué ves?", images=[IMAGE])
    assert (await model.generate_content_async(request("¿Qué ves?"))).content == "ok"
    assert "no puede ver imágenes" in inner.seen[-1][2]["content"]
