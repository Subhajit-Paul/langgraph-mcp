# LangGraph ReAct Agent · Code Gen → Validate → Refine Pipeline

A LangGraph **StateGraph** that wires three specialised **ReAct agents** into
an iterative pipeline:

```
Generate  ──►  Validate  ──►  (passed?)  ──►  END
                  ▲               │ no
                  └──  Refine  ◄──┘
```

Each node is a dedicated ReAct agent (its own system prompt + MCP tools).
The pipeline loops until validation passes or `max_iterations` is reached.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  User spec (natural language)                               │
│       │                                                     │
│  ┌────▼────────────────────────────────────────────────┐   │
│  │  LangGraph  StateGraph  (CodePipelineState)          │   │
│  │                                                      │   │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐         │   │
│  │  │ generate │──►│ validate │──►│  refine  │──┐      │   │
│  │  │ (ReAct)  │   │ (ReAct)  │   │ (ReAct)  │  │      │   │
│  │  └──────────┘   └────┬─────┘   └──────────┘  │      │   │
│  │                      │ passed?        ▲        │      │   │
│  │                      └──── END        └────────┘      │   │
│  └──────────────────────────────────────────────────────┘   │
│       │  SSE transport (all agents share these tools)        │
│       ▼                                                     │
│   MCP Server  192.168.17.245:6969                           │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Layout

```
langgraph-mcp-agent/
├── main.py                 # CLI: pipeline | agent sub-commands + REPL
├── src/
│   ├── state.py            # CodePipelineState TypedDict + ValidationResult
│   ├── pipeline.py         # StateGraph: generate → validate → refine
│   ├── agent.py            # Original single-agent (backward compat)
│   ├── config.py           # MCP URL, LLM factory, env vars
│   └── prompts.py          # CODE_GEN / CODE_VALIDATE / CODE_REFINE prompts
├── tests/
│   ├── test_agent.py       # Original agent tests
│   └── test_pipeline.py    # Pipeline: state, routing, nodes, smoke, integration
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env         # add your API key

# Generate, validate, and refine a function
python main.py pipeline "write a binary search function"

# Specify language and max refinement iterations
python main.py pipeline "write a REST client" --lang typescript --iters 4

# Stream intermediate node updates
python main.py pipeline "fibonacci generator" --stream

# Interactive REPL
python main.py
```

---

## Pipeline State

`CodePipelineState` flows through every node:

| Field            | Set by      | Description                              |
|------------------|-------------|------------------------------------------|
| `user_request`   | caller      | Original spec                            |
| `language`       | caller      | Target language (e.g. `python`)          |
| `generated_code` | generate / refine | Latest code version               |
| `validation`     | validate    | `{passed, score, issues, suggestions}`   |
| `iteration`      | refine      | Refinement cycle count                   |
| `max_iterations` | caller      | Hard cap (default 3)                     |
| `messages`       | all nodes   | Full conversation history (auto-merged)  |
| `final_code`     | run_pipeline| Alias for `generated_code` at exit       |

---

## Agents & Prompts

| Agent     | Prompt constant       | Focus                                      |
|-----------|-----------------------|--------------------------------------------|
| Generate  | `CODE_GEN_PROMPT`     | Writes idiomatic, typed, documented code   |
| Validate  | `CODE_VALIDATE_PROMPT`| Audits syntax/style/logic/security via MCP |
| Refine    | `CODE_REFINE_PROMPT`  | Fixes all issues, outputs changelog table  |

Edit `src/prompts.py` to customise any agent's behaviour.

---

## Configuration

| Variable       | Default              | Description                                    |
|----------------|----------------------|------------------------------------------------|
| `MCP_HOST`     | `192.168.17.245`     | MCP server IP                                  |
| `MCP_PORT`     | `6969`               | MCP server port                                |
| `MCP_PATH`     | `/sse`               | SSE endpoint path                              |
| `LLM_PROVIDER` | `openai`             | `openai` / `anthropic` / `google` / `ollama`   |
| `LLM_MODEL`    | `gpt-4o`             | Model name for chosen provider                 |

---

## Running Tests

```bash
# Unit + smoke tests (no MCP server needed)
pytest tests/ -v

# Include integration tests (needs live MCP at 192.168.17.245:6969)
pytest tests/ -v -m integration --run-integration
```
