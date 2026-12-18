# GEN-AI-3: LangChain Runnables & LCEL Guide

A hands-on guide to **LangChain Expression Language (LCEL)** and **Runnables**, with working examples using `ChatGroq`, `ChatPromptTemplate`, and `StrOutputParser`.

---

## Table of Contents

1. [What is a Runnable?](#what-is-a-runnable)
2. [Setup & Installation](#setup--installation)
3. [Core Runnables in Detail](#core-runnables-in-detail)
   - [1. `RunnableSequence` (`|` Pipe Operator)](#1-runnablesequence--pipe-operator)
   - [2. `RunnableParallel`](#2-runnableparallel)
   - [3. `RunnableLambda`](#3-runnablelambda)
   - [4. `RunnablePassthrough`](#4-runnablepassthrough)
4. [Quick Reference: `from_template` vs `from_messages`](#quick-reference-from_template-vs-from_messages)
5. [Project Files](#project-files)

---

## What is a Runnable?

In LangChain, a **Runnable** is the standard building block for creating AI workflows. Prompts, chat models, output parsers, retrievers, and custom functions all implement the `Runnable` interface.

Because every component shares the same interface, you can:
- **Chain them together** using the pipe operator (`|`), where the output of one step becomes the input of the next.
- **Call any chain** using consistent methods:
  - `.invoke(input)` — run once on a single input
  - `.batch([input1, input2])` — run on multiple inputs
  - `.stream(input)` — stream tokens/chunks as they are generated

---

## Setup & Installation

1. **Install dependencies** from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables** in `.env`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Run any example script**:
   ```bash
   python sequencerunnable.py
   python parallelSequence.py
   python runnablePassthrough.py
   ```

---

## Core Runnables in Detail

### 1. `RunnableSequence` (`|` Pipe Operator)

**What it does:**  
Runs components **sequentially** (one after another). The output of step 1 is passed directly as the input to step 2, and so on.

```text
Input  ──▶  Prompt  ──▶  Model  ──▶  StrOutputParser  ──▶  Output (str)
```

**Example** (from [`sequencerunnable.py`](sequencerunnable.py)):

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Model
model = ChatGroq(model="openai/gpt-oss-120b")

# 2. Prompt
promt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple word"
)

# 3. Output Parser
parser = StrOutputParser()

# 4. Sequential Chain (RunnableSequence)
chain = promt | model | parser

result = chain.invoke("Machine Learning")
print(result)
```

**How it flows:**
1. `promt` formats `"Machine Learning"` into a prompt message.
2. `model` generates an `AIMessage` response.
3. `parser` (`StrOutputParser`) extracts the plain text string from the `AIMessage`.

---

### 2. `RunnableParallel`

**What it does:**  
Runs multiple chains **in parallel** on the same input (or different slices of the input) and returns a **dictionary** combining each branch's result.

```text
              ┌──▶  Branch "short"    ──▶  Short Summary
Input dict ───┤
              └──▶  Branch "details"  ──▶  Detailed Explanation
```

**Example** (from [`parallelSequence.py`](parallelSequence.py)):

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

model = ChatGroq(model="openai/gpt-oss-120b")

short_promt = ChatPromptTemplate.from_template("Explain {topic} in 1-2 lines")
detail_promt = ChatPromptTemplate.from_template("Explain {topic} in details")
parser = StrOutputParser()

chain = RunnableParallel({
    "short": RunnableLambda(lambda x: x["short"]) | short_promt | model | parser,
    "details": RunnableLambda(lambda x: x["details"]) | detail_promt | model | parser,
})

res = chain.invoke({
    "short": {"topic": "Machine Learning"},
    "details": {"topic": "Deep Learning"},
})

print(res["short"])
print(res["details"])
```

**Why it's useful:**
- Both branches execute concurrently instead of waiting for one to finish before starting the next.
- Returns structured output (`{"short": ..., "details": ...}`), making downstream handling clean.

---

### 3. `RunnableLambda`

**What it does:**  
Wraps any normal Python function (or `lambda`) into a `Runnable` so it can be placed inside a `|` pipeline.

```text
Input  ──▶  RunnableLambda(fn)  ──▶  Transformed Output  ──▶  Next Runnable
```

**Example:**

```python
from langchain_core.runnables import RunnableLambda

# Extract a specific key from a dictionary input
extract_short = RunnableLambda(lambda x: x["short"])

# Or wrap a regular Python function
def clean_text(text: str) -> str:
    return text.strip().upper()

cleaner = RunnableLambda(clean_text)
```

In [`parallelSequence.py`](parallelSequence.py), `RunnableLambda(lambda x: x["short"])` and `RunnableLambda(lambda x: x["details"])` route each part of the input dictionary to its corresponding prompt.

---

### 4. `RunnablePassthrough`

**What it does:**  
Passes its input **unchanged** to the output. It is most commonly used inside `RunnableParallel` when you want to **keep the previous step's output** alongside a new transformed/LLM-generated output.

```text
                        ┌──▶  RunnablePassthrough()              ──▶  "code" (original code)
Topic ──▶ seq (code) ───┤
                        └──▶  explain_promt | model | parser     ──▶  "explaination"
```

**Example** (from [`runnablePassthrough.py`](runnablePassthrough.py)):

```python
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

model = ChatGroq(model="openai/gpt-oss-120b")

code_promt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "{topic}"),
])

explain_promt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpfull assistent who explain code in simple term "),
    ("human", "Expalin the following code in simple word:\n{code} "),
])

parser = StrOutputParser()

# Step 1: Generate code (returns a string)
seq = code_promt | model | parser

# Step 2: Keep the generated code AND generate an explanation in parallel
seq2 = RunnableParallel({
    "code": RunnablePassthrough(),
    "explaination": explain_promt | model | parser,
})

# Combine into a single chain
chain = seq | seq2

res = chain.invoke({"topic": "Write a code for palindrome number"})

print(res["code"])
print(res["explaination"])
```

#### Bonus: `RunnablePassthrough.assign()`
If your input is a dictionary and you want to **keep all existing keys** while adding a new computed key, you can use `.assign()`:

```python
from langchain_core.runnables import RunnablePassthrough

chain = RunnablePassthrough.assign(
    word_count=lambda x: len(x["code"].split())
)
```

---

## Quick Reference: `from_template` vs `from_messages`

| Method | Expected Input | Use Case |
|---|---|---|
| `ChatPromptTemplate.from_template("...")` | A single `str` | Simple single-turn prompts |
| `ChatPromptTemplate.from_messages([...])` | A `list` of `(role, template)` tuples | Multi-role prompts (`"system"`, `"human"`, `"ai"`) |

**Common mistake to avoid:**
- Do **not** pass a list of tuples to `from_template([...])` — that raises `TypeError: expected str, got list`. Use `from_messages([...])` instead.

---

## Project Files

| File | Description |
|---|---|
| [`sequencerunnable.py`](sequencerunnable.py) | Basic sequential LCEL chain (`prompt \| model \| parser`) |
| [`parallelSequence.py`](parallelSequence.py) | Parallel branches using `RunnableParallel` and `RunnableLambda` |
| [`runnablePassthrough.py`](runnablePassthrough.py) | Chaining code generation + explanation while preserving both outputs via `RunnablePassthrough` |
| [`requirements.txt`](requirements.txt) | Python dependencies |
