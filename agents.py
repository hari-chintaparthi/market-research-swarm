import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
from crewai import Agent, Task, LLM
from crewai.tools import tool
from utils import web_search

# Apply monkey patch to fix CrewAI cache_breakpoint bug on Groq
try:
    import crewai.llms.cache as _crewai_cache
    _crewai_cache.mark_cache_breakpoint = lambda msg: msg
except Exception as e:
    pass

# Load environment variables
load_dotenv()

# Setup LLM based on user selection or key presence
groq_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("MODEL_NAME", "groq/llama-3.3-70b-versatile")
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Configure LLM object
if "groq" in model_name.lower():
    if not groq_key:
        print("WARNING: GROQ_API_KEY not found in environment. Falling back to local Ollama (llama3.2).")
        llm = LLM(
            model="ollama/llama3.2",
            base_url=ollama_base_url
        )
    else:
        llm = LLM(
            model=model_name,
            api_key=groq_key
        )
else:
    # Use Ollama local model
    llm = LLM(
        model=model_name,
        base_url=ollama_base_url
    )



# -----------------------------------------------------------------------------
# 1. Structured Data Schema using Pydantic
# -----------------------------------------------------------------------------
class MarketMetrics(BaseModel):
    years: List[int] = Field(
        description="Chronological list of years for which market size data is available (e.g., [2021, 2022, 2023, 2024])"
    )
    market_sizes: List[float] = Field(
        description="Market size values in Billions USD corresponding to each year (e.g., [15.2, 17.5, 20.1, 23.4])"
    )
    claimed_cagr: float = Field(
        description="The CAGR (%) reported directly in reports or articles. If multiple, use the most standard overall CAGR."
    )
    claimed_yoy_growth: List[float] = Field(
        description="YoY growth rates (%) reported for each transition (size: len(years)-1). If not explicitly stated, compute them."
    )
    key_drivers: List[str] = Field(
        description="List of top 3-5 primary growth drivers or catalysts for this market."
    )

# -----------------------------------------------------------------------------
# 2. CrewAI Tools
# -----------------------------------------------------------------------------
@tool("WebSearchTool")
def ddg_search_tool(query: str) -> str:
    """
    Search the web using DuckDuckGo to gather current statistics, reports, 
    and qualitative facts about a market, industry, or company.
    """
    return web_search(query)

# -----------------------------------------------------------------------------
# 3. CrewAI Agents Definition
# -----------------------------------------------------------------------------
researcher = Agent(
    role="Lead Market Intelligence Researcher",
    goal="Search the web and gather high-quality, up-to-date data, sizes, CAGR, and qualitative details for the topic: {topic}",
    backstory=(
        "You are an elite research analyst. You have a knack for finding credible reports "
        "and extracting precise chronological details, growth figures, and key industry trends."
    ),
    tools=[ddg_search_tool],
    llm=llm,
    verbose=True
)

analyst = Agent(
    role="Market Data and Financial Analyst",
    goal="Extract quantitative metrics (years, market sizes, claimed CAGR, and YoY rates) from research and format them into the Pydantic schema.",
    backstory=(
        "You are a meticulous financial analyst. Your job is to extract raw structured statistics "
        "from written research, formatting them into structured fields while ensuring no numbers are hallucinated."
    ),
    llm=llm,
    verbose=True
)

writer = Agent(
    role="Principal Industry Report Writer",
    goal="Synthesize the research, verified numbers, NumPy mathematical checks, and user feedback into a stunning, publication-ready report.",
    backstory=(
        "You are a master business writer. You craft executive-ready summaries and reports, "
        "making numbers and trends digestible. You maintain transparency about calculation "
        "verifications to highlight analytical integrity."
    ),
    llm=llm,
    verbose=True
)

# -----------------------------------------------------------------------------
# 4. CrewAI Tasks Definition
# -----------------------------------------------------------------------------
def get_research_task(topic: str) -> Task:
    return Task(
        description=(
            f"Search the web extensively for the topic: '{topic}'.\n"
            "Guidance:\n"
            "1. Keep your web search tool queries simple and clean (e.g. 'KTM RC 390 vs KTM Duke 390' or 'KTM RC 390 price specs'). Avoid complex, wordy query structures.\n"
            "2. If the topic is a corporate market/industry (e.g. EV charging): Extract chronological market sizes (Billions USD), claimed CAGR (%), YoY rates, and primary drivers.\n"
            "3. If the topic is a consumer comparison (e.g. RC 390 vs Duke 390): Extract pricing, technical specs (displacement, horsepower, seat height), pros/cons, and review comparisons. Complete the years and market size fields in the schema using relevant numerical variables (like release model years e.g., [2024, 2025, 2026] and model prices or engine displacements) to maintain pipeline structure.\n"
            "Format your response as a detailed research report outline with all source facts and data."
        ),
        expected_output="A structured research draft detailing search findings, specifications or metrics, and source URLs.",
        agent=researcher
    )

def get_analysis_task(research_draft: str) -> Task:
    return Task(
        description=(
            "Extract market metrics from the research draft below and format them into the MarketMetrics schema:\n"
            "--- \n"
            f"{research_draft}\n"
            "--- \n"
            "Guidance for schema fields:\n"
            "- If this is a corporate market: extract chronological years, sizes (Billions USD), claimed CAGR (%), and YoY growth rates.\n"
            "- If this is a consumer comparison: map years to model years (e.g. [2024, 2025]) and sizes to prices in thousand USD or engine sizes (e.g. [5.8, 6.2] or [373.0, 399.0]) to keep the Pydantic schema consistent. Set claimed CAGR to the percent difference and fill YoY growth accordingly.\n"
            "Ensure the output conforms exactly to the MarketMetrics model requirements."
        ),
        expected_output="JSON data matching the MarketMetrics Pydantic schema structure.",
        agent=analyst,
        output_json=MarketMetrics
    )

def get_write_task(topic: str, research_draft: str, financial_data: str, verification_report: str, user_feedback: str) -> Task:
    # Ensure feedback message is helpful
    feedback_clause = f"User Feedback to incorporate:\n{user_feedback}\n" if user_feedback else "No additional user feedback provided; proceed with findings."
    
    return Task(
        description=(
            f"Synthesize a final, executive-ready market research report for: '{topic}'.\n"
            "You must integrate the following elements:\n"
            f"1. Research Intelligence Draft:\n{research_draft}\n\n"
            f"2. Extracted Data Metrics:\n{financial_data}\n\n"
            f"3. Mathematical Verification Report (NumPy outputs):\n{verification_report}\n\n"
            f"4. {feedback_clause}\n\n"
            "Formatting Guidelines:\n"
            "- Structure with clear headings: Executive Summary, Market Dynamics (Drivers & Challenges), Financial Analysis, and Conclusion.\n"
            "- Include a Markdown table with the columns: [Year, Market Size (USD Billions), Claimed YoY Growth (%), NumPy Calculated YoY Growth (%)].\n"
            "- Create an 'Analytical Integrity & Verification' section. Explicitly state whether the agent-claimed CAGR/YoY calculations matched the mathematically correct numbers checked via NumPy.\n"
            "- Ensure the style is professional, polished, and ready for a C-suite presentation."
        ),
        expected_output="A complete, professional market research report in markdown format.",
        agent=writer
    )
