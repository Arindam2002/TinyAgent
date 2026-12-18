# TinyAgent

My build-along for [*An Illustrated Guide to AI Agents*](https://ai-agents-book.com) by Maarten Grootendorst and Jay Alammar (O'Reilly). The book builds a small agent called TinyAgent out of nothing but LLM calls, then adds memory, tools and planning a chapter at a time. I'm building it myself as I read, against a local model running on Ollama.

It's a for-fun work in progress, so it's still early.

## What's here so far

- `src/tinyagent/llm.py`: a small client for any OpenAI-compatible chat endpoint (Ollama by default), written with just the standard library, plus the `Trajectory` that records each step of a run.
- `src/tinyagent/agent.py`: the `TinyAgent` class. For now it takes one step: send the task to the model and record the answer. Memory, tools and planning are placeholders until I get to those chapters.
- `src/tinyagent/utils.py`: notebook display helpers, such as a viewer that renders a run's trajectory. These come from the [book's repo](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents).
- `notebooks/1. testing-local-model.ipynb`: the first runs against a local Gemma model.

## Running it

You need [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

```bash
ollama pull gemma4:e4b
uv sync
uv run main.py
```

`main.py` makes a single call to the model. The notebook in `notebooks/` runs the agent and shows its trajectory.
