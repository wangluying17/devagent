from openai import OpenAI
from devagent.runtime.metrics import TokenUsage
from devagent.runtime.errors import ProviderResponseError
from devagent.config import Settings


class DeepSeekProvider:
    def __init__(
        self,
        settings: Settings,
        *,
        max_retries: int = 1,
    ):
        if (
            type(max_retries) is not int
            or max_retries < 0
        ):
            raise ValueError(
                "max_retries must be a nonnegative integer"
            )

        # initialize the api client
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=60.0,
            max_retries=max_retries,
        )

        self.last_usage: TokenUsage | None = None
        self.model = settings.model

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> dict:
        if tool_choice not in (None, "auto", "none"):
            raise ValueError("Unsupported tool choice")
        # reset usage before each model request
        self.last_usage = None
        # build the model request
        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 2048,
            "extra_body": {
                "thinking": {
                    "type": "disabled"
                }
            }
        }

        # include tools only when provided
        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice or "auto"
        elif tool_choice == "none":
            request["tool_choice"] = "none"

        response = self.client.chat.completions.create(
            **request
        )
        # retain usage separately from model messages
        self.last_usage = TokenUsage.from_response(
            response
        )

        choice = response.choices[0]

        if choice.finish_reason not in (
            "stop", "tool_calls"
        ):
            raise ProviderResponseError("Unexpected model finish reason")

        message = choice.message
        if (choice.finish_reason == "tool_calls") != bool(message.tool_calls):
            raise ProviderResponseError("Inconsistent model tool call response")

        # normalize the response for the agent runtime
        result = {
            "role": "assistant",
            "content": message.content
        }

        if message.tool_calls:
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                }
                for call in message.tool_calls
            ]

        return result
