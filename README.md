# InsureLLM RAG Knowledge Worker

An AI-powered question-answering system for **InsureLLM**, a fictional Insurance Tech company.  
Built with Retrieval-Augmented Generation (RAG), ChromaDB, and OpenAI — featuring an advanced pipeline with domain-aware query expansion, LLM reranking, and a self-evaluation loop.

---

## What is RAG?

Large Language Models have a fixed knowledge cutoff and no access to private data.  
**RAG (Retrieval-Augmented Generation)** solves this by:

1. Storing company documents as vector embeddings in a database
2. When a question arrives, retrieving the most relevant chunks
3. Injecting those chunks into the LLM's context so it can answer accurately

This means the LLM answers from *your* data — not from general internet knowledge.

---

## Project Architecture

```
knowledge-base/
├── company/       → About InsureLLM, culture, careers
├── employees/     → Individual employee profiles
├── products/      → Product specs (Carllm, Homellm, Healthllm, etc.)
└── contracts/     → Contract templates and agreements

rag/
├── ingest.py      → Documents → LLM chunking → embeddings → ChromaDB
└── answer.py      → Question → query expansion → retrieval → reranking → LLM → answer
                                                                         ↑
                                                              Self-Evaluation Loop
```

---

## Advanced RAG Pipeline

The `rag/` module implements three techniques that go beyond a basic retrieval pipeline:

### 1. Domain-aware Query Expansion

Instead of searching with just the original question, the system generates **3 alternative queries** that know InsureLLM's vocabulary:

```
User asks: "Who won the IIOTY award?"

Without domain context → wrong queries:
  - "IoT Year award winner"             ← IIOTY misread as IoT
  - "Industrial Internet of Things 2023"

With domain context → correct queries:
  - "InsureLLM Innovator of the Year recipient"
  - "employee award winner InsureLLM"
  - "IIOTY winner recognition"
```

This directly improves **MRR** (how high in the results the right chunk appears).

### 2. Holistic Detection

For broad questions like *"describe the company"* or *"what products does InsureLLM have?"*, a simple top-k search may miss documents entirely. The system detects these questions and injects one representative chunk from **every source document**, guaranteeing full knowledge base coverage.

### 3. Self-Evaluation Loop

After generating an answer, a lightweight LLM judge scores it 1–5 for accuracy, completeness, and relevance. If the score is below 4.0, the answer is regenerated with specific feedback — up to 3 attempts. Only the best-scored answer is returned.

```
Generate answer → Score (1–5) → ≥4.0? Return it
                      ↓ No
               Retry with feedback → Score → ...
```

---

## Evaluation Results

Evaluated across **150 test questions** in 7 categories:
`direct_fact`, `temporal`, `comparative`, `numerical`, `relationship`, `spanning`, `holistic`

| Metric | Score |
|---|---|
| MRR | ~0.91+ |
| nDCG | ~0.90+ |
| Keyword Coverage | ~96%+ |

Run the evaluation dashboard to get your own numbers (see below).

---

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- OpenAI API key

### Installation

```bash
git clone https://github.com/your-username/insurellm-rag.git
cd insurellm-rag
uv sync
```

### Environment variables

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# then open .env and set OPENAI_API_KEY=sk-...
```

### Build the vector database

This only needs to be done **once**. It chunks every document with an LLM, generates embeddings, and saves to ChromaDB:

```bash
uv run rag/ingest.py
```

> **Cost estimate:** Uses GPT-4.1-nano for chunking + `text-embedding-3-large` for embeddings.  
> ~$0.10–0.20 for the full knowledge base.

---

## Running the apps

### Chat interface

```bash
uv run app.py
```

Opens an interactive Gradio chatbot at `http://127.0.0.1:7860`.  
The right panel shows which chunks from the knowledge base were used to answer each question.

### Evaluation dashboard

```bash
uv run evaluator.py
```

Visual dashboard showing MRR, nDCG, and keyword coverage by question category,  
plus answer quality scores (accuracy / completeness / relevance) via LLM-as-judge.

### CLI evaluation (single test)

```bash
uv run evaluation/eval.py 42   # evaluate test question #42
```

---

## Project Structure

```
├── app.py                   # Gradio chat UI
├── evaluator.py             # Gradio evaluation dashboard
├── .env.example             # Template for environment variables
├── knowledge-base/          # Source documents (markdown)
│   ├── company/
│   ├── employees/
│   ├── products/
│   └── contracts/
├── rag/                     # Core RAG pipeline
│   ├── __init__.py
│   ├── ingest.py            # LLM-assisted chunking + embedding + ChromaDB storage
│   └── answer.py            # Query expansion + retrieval + reranking + self-eval
└── evaluation/
    ├── eval.py              # Retrieval (MRR/nDCG) + answer quality evaluation
    ├── test.py              # Test loader (TestQuestion model)
    └── tests.jsonl          # 150 test questions with reference answers
```

---

## Tech Stack

- **LLM**: GPT-4.1-nano via [LiteLLM](https://github.com/BerriAI/litellm)
- **Embeddings**: `text-embedding-3-large` (OpenAI)
- **Vector Store**: [ChromaDB](https://www.trychroma.com/)
- **UI**: [Gradio](https://gradio.app/)
- **Structured outputs**: [Pydantic](https://docs.pydantic.dev/)
- **Retry logic**: [tenacity](https://tenacity.readthedocs.io/)
- **Package manager**: [uv](https://docs.astral.sh/uv/)

---

## Key Concepts Demonstrated

- RAG pipeline design and implementation from scratch
- Vector embeddings and semantic similarity search
- LLM-assisted document chunking (headline + summary + original text)
- Domain-aware query expansion and reranking strategies
- LLM-as-judge evaluation framework
- MRR and nDCG retrieval metrics
- Self-evaluation loops for answer quality control
- Gradio UI for chat and analytics dashboards

---

*Built as part of Ed Donner's [LLM Engineering course](https://www.udemy.com/course/llm-engineering-master-ai-and-llms/).*

---

---

# InsureLLM RAG Knowledge Worker — Versión en Español

Sistema de preguntas y respuestas impulsado por IA para **InsureLLM**, una empresa ficticia de tecnología de seguros.  
Construido con Retrieval-Augmented Generation (RAG), ChromaDB y OpenAI — con un pipeline avanzado que incluye expansión de consultas, reranking con LLM y un bucle de autoevaluación.

---

## ¿Qué es RAG?

Los modelos de lenguaje tienen una fecha de corte fija y no tienen acceso a datos privados.  
**RAG (Retrieval-Augmented Generation)** resuelve esto de la siguiente manera:

1. Almacenando documentos de la empresa como embeddings vectoriales en una base de datos
2. Cuando llega una pregunta, recuperando los fragmentos más relevantes
3. Inyectando esos fragmentos en el contexto del LLM para que pueda responder con precisión

Esto significa que el LLM responde desde *tus* datos — no desde el conocimiento general de internet.

---

## Arquitectura del Proyecto

```
knowledge-base/
├── company/       → Sobre InsureLLM, cultura, carreras
├── employees/     → Perfiles individuales de empleados
├── products/      → Especificaciones de productos (Carllm, Homellm, Healthllm, etc.)
└── contracts/     → Plantillas de contratos y acuerdos

rag/
├── ingest.py      → Documentos → chunking con LLM → embeddings → ChromaDB
└── answer.py      → Pregunta → expansión de consulta → recuperación → reranking → LLM → respuesta
                                                                              ↑
                                                                   Bucle de Autoevaluación
```

---

## Pipeline RAG Avanzado

El módulo `rag/` implementa tres técnicas que van más allá de un pipeline de recuperación básico:

### 1. Expansión de Consultas con Contexto de Dominio

En lugar de buscar solo con la pregunta original, el sistema genera **3 consultas alternativas** que conocen el vocabulario de InsureLLM:

```
El usuario pregunta: "¿Quién ganó el premio IIOTY?"

Sin contexto de dominio → consultas incorrectas:
  - "IoT Year award winner"             ← IIOTY interpretado como IoT
  - "Industrial Internet of Things 2023"

Con contexto de dominio → consultas correctas:
  - "InsureLLM Innovator of the Year recipient"
  - "employee award winner InsureLLM"
  - "IIOTY winner recognition"
```

Esto mejora directamente el **MRR** (qué tan alto aparece el fragmento correcto en los resultados).

### 2. Detección Holística

Para preguntas amplias como *"describí la empresa"* o *"¿qué productos tiene InsureLLM?"*, una búsqueda top-k simple puede omitir documentos enteros. El sistema detecta estas preguntas e inyecta un fragmento representativo de **cada documento fuente**, garantizando cobertura total de la base de conocimiento.

### 3. Bucle de Autoevaluación

Después de generar una respuesta, un juez LLM liviano la puntúa del 1 al 5 en precisión, completitud y relevancia. Si el puntaje es menor a 4.0, la respuesta se regenera con retroalimentación específica — hasta 3 intentos. Solo se devuelve la respuesta con mejor puntaje.

```
Generar respuesta → Puntuar (1–5) → ≥4.0? Devolverla
                         ↓ No
              Reintentar con feedback → Puntuar → ...
```

---

## Resultados de Evaluación

Evaluado sobre **150 preguntas de prueba** en 7 categorías:
`direct_fact`, `temporal`, `comparative`, `numerical`, `relationship`, `spanning`, `holistic`

| Métrica | Puntaje |
|---|---|
| MRR | ~0.91+ |
| nDCG | ~0.90+ |
| Cobertura de Keywords | ~96%+ |

Ejecutá el dashboard de evaluación para obtener tus propios números (ver más abajo).

---

## Instalación

### Requisitos

- Python 3.11+
- Gestor de paquetes [uv](https://docs.astral.sh/uv/)
- API key de OpenAI

### Instalación

```bash
git clone https://github.com/your-username/insurellm-rag.git
cd insurellm-rag
uv sync
```

### Variables de entorno

Copiá `.env.example` a `.env` y agregá tu clave:

```bash
cp .env.example .env
# luego abrí .env y configurá OPENAI_API_KEY=sk-...
```

### Construir la base de datos vectorial

Esto solo se hace **una vez**. Divide cada documento con un LLM, genera embeddings y los guarda en ChromaDB:

```bash
uv run rag/ingest.py
```

> **Costo estimado:** Usa GPT-4.1-nano para el chunking + `text-embedding-3-large` para los embeddings.  
> ~$0.10–0.20 para la base de conocimiento completa.

---

## Ejecutar las apps

### Interfaz de chat

```bash
uv run app.py
```

Abre un chatbot interactivo en Gradio en `http://127.0.0.1:7860`.  
El panel derecho muestra qué fragmentos de la base de conocimiento se usaron para responder cada pregunta.

### Dashboard de evaluación

```bash
uv run evaluator.py
```

Dashboard visual con MRR, nDCG y cobertura de keywords por categoría de pregunta,  
más puntajes de calidad de respuesta (precisión / completitud / relevancia) vía LLM-as-judge.

### Evaluación por CLI (pregunta individual)

```bash
uv run evaluation/eval.py 42   # evaluar la pregunta de prueba #42
```

---

## Estructura del Proyecto

```
├── app.py                   # Interfaz de chat en Gradio
├── evaluator.py             # Dashboard de evaluación en Gradio
├── .env.example             # Plantilla de variables de entorno
├── knowledge-base/          # Documentos fuente (markdown)
│   ├── company/
│   ├── employees/
│   ├── products/
│   └── contracts/
├── rag/                     # Pipeline RAG principal
│   ├── __init__.py
│   ├── ingest.py            # Chunking asistido por LLM + embeddings + ChromaDB
│   └── answer.py            # Expansión de consulta + recuperación + reranking + autoevaluación
└── evaluation/
    ├── eval.py              # Evaluación de retrieval (MRR/nDCG) + calidad de respuesta
    ├── test.py              # Cargador de tests (modelo TestQuestion)
    └── tests.jsonl          # 150 preguntas de prueba con respuestas de referencia
```

---

## Stack Tecnológico

- **LLM**: GPT-4.1-nano via [LiteLLM](https://github.com/BerriAI/litellm)
- **Embeddings**: `text-embedding-3-large` (OpenAI)
- **Base de datos vectorial**: [ChromaDB](https://www.trychroma.com/)
- **UI**: [Gradio](https://gradio.app/)
- **Salidas estructuradas**: [Pydantic](https://docs.pydantic.dev/)
- **Lógica de reintentos**: [tenacity](https://tenacity.readthedocs.io/)
- **Gestor de paquetes**: [uv](https://docs.astral.sh/uv/)

---

## Conceptos Clave Demostrados

- Diseño e implementación de pipeline RAG desde cero
- Embeddings vectoriales y búsqueda por similitud semántica
- Chunking de documentos asistido por LLM (headline + resumen + texto original)
- Estrategias de expansión de consultas y reranking
- Framework de evaluación LLM-as-judge
- Métricas de retrieval MRR y nDCG
- Bucles de autoevaluación para control de calidad de respuestas
- UI en Gradio para chat y dashboards analíticos

---

*Construido como parte del curso [LLM Engineering de Ed Donner](https://www.udemy.com/course/llm-engineering-master-ai-and-llms/).*
