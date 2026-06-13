# Collaborative Multi-Agent Market Research Swarm

This project is a clean, production-ready implementation of an AI-driven market research swarm. It showcases advanced agentic topics including role-based multi-agent teams (CrewAI), stateful orchestration (LangGraph), mathematical cross-verification (NumPy), structured output validation (Pydantic), and Human-in-the-Loop (HITL) review via a Streamlit interface.

---

## 🌟 Key Features

1. **Role-Based Collaboration**: Uses CrewAI to deploy a Researcher, Financial Analyst, and Writer agent with specialized roles, backstories, and capabilities.
2. **Stateful Graph Orchestration**: Leverages LangGraph to handle the state transitions and execution nodes of the swarm.
3. **Mathematical Verification (NumPy)**: Automatically calculates and verifies CAGR (Compound Annual Growth Rate) and Year-over-Year (YoY) growth rates from the analyst's findings to ensure math consistency and eliminate LLM hallucinations.
4. **Human-in-the-Loop (HITL) Gating**: Pauses the execution after numerical analysis. The user can inspect the data, read the draft, and choose to approve it or provide text-based feedback to steer the Writer.
5. **Interactive UI**: A sleek, dark-themed Streamlit dashboard providing live logs, financial data visualization, a HITL decision interface, and a final download manager for the markdown reports.

---

## 🛠️ Technology Stack

- **Agent Orchestration**: CrewAI & LangGraph
- **LLM API Provider**: Groq API (Default model: `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`) with local Ollama (`llama-3.2-3b`) fallback
- **Data & Verification**: NumPy & Pydantic
- **Web Search**: DuckDuckGo Search API
- **User Interface**: Streamlit
- **Configuration**: Python Dotenv

---

## 📂 Project Structure

```text
market-research-swarm/
├── requirements.txt   # Core python dependencies
├── .env.example       # Template for environment variables
├── utils.py           # DDG search and NumPy math check utilities
├── agents.py          # CrewAI agents, tasks, and Pydantic schema
├── graph.py           # LangGraph state management & workflow setup
├── ui.py              # Streamlit frontend & application loop
└── README.md          # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9 - 3.11
- A Groq API Key (get one for free at [console.groq.com](https://console.groq.com/)) or a running instance of Ollama.

### 2. Installation
Clone or navigate to the workspace, create a virtual environment, and install dependencies:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment Setup
Copy `.env.example` to `.env` and fill in your credentials:
```bash
copy .env.example .env
```
Inside `.env`, configure:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
# Optional settings
# MODEL_NAME=groq/llama-3.3-70b-versatile
# OLLAMA_BASE_URL=http://localhost:11434
```

### 4. Running the Application
Launch the Streamlit web dashboard:
```bash
streamlit run ui.py
```
Open the browser at `http://localhost:8501`.

---

## 🧠 Workflows Explained

```mermaid
graph TD
    Start[User Inputs Topic] --> Research[Researcher Agent: DDG Web Search]
    Research --> Analyze[Financial Analyst Agent: Pydantic Parsing]
    Analyze --> Verify[NumPy Verification Node: CAGR & YoY Math Checks]
    Verify --> Interrupt[HITL Gate: Pause Graph]
    Interrupt --> UserReview{User Action}
    UserReview -- Approve --> Writer[Writer Agent: Final Synthesis]
    UserReview -- Feedback --> WriteFeedback[Append Feedback to State]
    WriteFeedback --> Writer
    Writer --> FinalReport[Output Markdown Report & Visuals]
```
