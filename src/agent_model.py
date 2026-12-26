import os
from time import monotonic, sleep

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.agent_state import DEFAULT_BUDGET

REQUEST_INTERVAL = 6.5


class RateLimitedModel:
    def __init__(self, model):
        self.model = model
        self.bound_model = model
        self.last_request = None

    def bind_tools(self, tools):
        self.bound_model = self.model.bind_tools(tools)
        return self

    def invoke(self, messages, **kwargs):
        allow_tools = kwargs.pop("allow_tools", True)
        remaining = kwargs.pop("timeout", 60.0)
        started = monotonic()

        if self.last_request is not None:
            delay = REQUEST_INTERVAL - (monotonic() - self.last_request)

            if delay > 0:
                if delay >= remaining:
                    raise TimeoutError("Insufficient request budget")

                sleep(delay)

        remaining -= monotonic() - started

        if remaining <= 0:
            raise TimeoutError("Request deadline exceeded")

        self.last_request = monotonic()

        active_model = self.bound_model if allow_tools else self.model
        return active_model.invoke(
            messages,
            timeout=min(60.0, remaining),
            **kwargs,
        )


def create_model(budget=DEFAULT_BUDGET):
    load_dotenv(".env")

    model = ChatOpenAI(
        model=os.environ["QUBRID_MODEL"],
        api_key=os.environ["QUBRID_API_KEY"],
        base_url=os.environ["QUBRID_BASE_URL"],
        reasoning_effort="medium",
        max_tokens=budget.max_completion_tokens,
        timeout=60,
        max_retries=0,
    )

    return RateLimitedModel(model)
