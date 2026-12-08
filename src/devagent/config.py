import os
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class Settings:
    api_key: str
    base_url: str
    model: str


def load_settings() -> Settings:
    # load environment variables from the current directory
    load_dotenv(Path.cwd() / ".env")

    api_key = os.getenv("DEEPSEEK_API_KEY")

    # check whether the api key is configured
    if not api_key or api_key == "your_api_key_here":
        raise ValueError("DEEPSEEK_API_KEY is not configured")

    return Settings(
        api_key=api_key,
        base_url=os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com"
        ),
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-flash"
        )
    )
