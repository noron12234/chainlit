import asyncio
from typing import Union

from literalai import ChatGeneration, CompletionGeneration

from chainlit.context import local_steps
from chainlit.step import Step
from chainlit.utils import check_module_version, timestamp_utc

# The event loop only keeps weak references to tasks, so a task whose only
# reference was the create_task() call can be garbage collected before it
# completes. Hold each one until it completes.
_background_tasks: set[asyncio.Task] = set()


def instrument_openai():
    if not check_module_version("openai", "1.0.0"):
        raise ValueError(
            "Expected OpenAI version >= 1.0.0. Run `pip install openai --upgrade`"
        )

    from literalai.instrumentation.openai import instrument_openai

    def on_new_generation(
        generation: Union["ChatGeneration", "CompletionGeneration"], timing
    ):
        previous_steps = local_steps.get()

        parent_id = previous_steps[-1].id if previous_steps else None

        step = Step(
            name=generation.model or generation.provider,
            type="llm",
            parent_id=parent_id,
        )
        step.generation = generation
        # Convert start/end time from seconds to milliseconds
        step.start = (
            timestamp_utc(timing.get("start"))
            if timing.get("start", None) is not None
            else None
        )
        step.end = (
            timestamp_utc(timing.get("end"))
            if timing.get("end", None) is not None
            else None
        )

        if isinstance(generation, ChatGeneration):
            step.input = generation.messages  # type: ignore
            step.output = generation.message_completion  # type: ignore
        else:
            step.input = generation.prompt  # type: ignore
            step.output = generation.completion  # type: ignore

        _task = asyncio.create_task(step.send())
        _background_tasks.add(_task)
        _task.add_done_callback(_background_tasks.discard)

    instrument_openai(None, on_new_generation)
