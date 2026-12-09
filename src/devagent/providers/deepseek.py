from openai import OpenAI
from devagent.runtime.metrics import TokenUsage
from devagent.config import Settings


class DeepSeekProvider:

    def __init__(self, settings: Settings):
        # initialize the api client
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=60.0,
            max_retries=1
        )
        self.last_usage: TokenUsage | None = None
        self.model = settings.model

    def complete( 
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> dict:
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
            request["tool_choice"] = "auto"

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
            raise RuntimeError(
                f"Unexpected finish reason: {choice.finish_reason}"
            )

        message = choice.message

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
