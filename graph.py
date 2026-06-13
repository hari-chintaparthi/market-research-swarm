from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from crewai import Crew, Process

# -----------------------------------------------------------------------------
# 1. State Definition
# -----------------------------------------------------------------------------
class SwarmState(TypedDict):
    topic: str
    research_draft: str
    financial_data: Optional[Dict[str, Any]]
    verification_report: Optional[Dict[str, Any]]
    user_feedback: Optional[str]
    final_report: Optional[str]
    logs: List[str]

# -----------------------------------------------------------------------------
# 2. Graph Nodes
# -----------------------------------------------------------------------------
def research_node(state: SwarmState) -> Dict[str, Any]:
    topic = state["topic"]
    
    # Initialize logs if not exists
    logs = state.get("logs", [])
    # Create a new list copy to avoid mutation bugs in state graph
    new_logs = list(logs)
    new_logs.append(f"🔍 **[Researcher Agent]** Starting search and market scanning for: *'{topic}'*")
    
    from agents import researcher, get_research_task
    task = get_research_task(topic)
    
    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )
    
    result = crew.kickoff()
    
    new_logs.append("✅ **[Researcher Agent]** Scanning completed. Raw research draft compiled.")
    
    return {
        "research_draft": str(result.raw),
        "logs": new_logs
    }

def analysis_node(state: SwarmState) -> Dict[str, Any]:
    draft = state["research_draft"]
    logs = state.get("logs", [])
    new_logs = list(logs)
    new_logs.append("📊 **[Financial Analyst Agent]** Extracting metrics and organizing into Pydantic schema...")
    
    from agents import analyst, get_analysis_task
    task = get_analysis_task(draft)
    
    crew = Crew(
        agents=[analyst],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )
    
    result = crew.kickoff()
    
    # Extract JSON output
    import json
    financial_data = {}
    try:
        if hasattr(result, "json_dict") and result.json_dict:
            financial_data = result.json_dict
        elif hasattr(result, "pydantic") and result.pydantic:
            financial_data = result.pydantic.model_dump()
        else:
            # Parse raw text for JSON blocks
            raw_text = result.raw.strip()
            if "```json" in raw_text:
                raw_text = raw_text.split("```json")[1].split("```")[0].strip()
            elif "```" in raw_text:
                raw_text = raw_text.split("```")[1].split("```")[0].strip()
            financial_data = json.loads(raw_text)
    except Exception as e:
        new_logs.append(f"⚠️ **[Financial Analyst Agent]** Error parsing structured metrics: {str(e)}. Creating fallback.")
        financial_data = {
            "years": [],
            "market_sizes": [],
            "claimed_cagr": 0.0,
            "claimed_yoy_growth": [],
            "key_drivers": []
        }
    
    # Run NumPy verification
    new_logs.append("🧮 **[NumPy Verification Engine]** Cross-verifying claimed growth rates and CAGR calculation consistency...")
    from utils import verify_financial_data
    verification = verify_financial_data(financial_data)
    
    if verification.get("has_math_errors", False):
        new_logs.append("⚠️ **[NumPy Verification Engine]** Discrepancy warning: Claims in text mismatch math checks!")
    else:
        new_logs.append("✅ **[NumPy Verification Engine]** Calculation check successful. Data is consistent.")
        
    return {
        "financial_data": financial_data,
        "verification_report": verification,
        "logs": new_logs
    }

def writer_node(state: SwarmState) -> Dict[str, Any]:
    topic = state["topic"]
    draft = state["research_draft"]
    financial_data = state.get("financial_data", {})
    verification = state.get("verification_report", {})
    feedback = state.get("user_feedback", "")
    logs = state.get("logs", [])
    
    new_logs = list(logs)
    new_logs.append("✍️ **[Writer Agent]** Synthesizing final report (incorporating math checks and feedback)...")
    
    from agents import writer, get_write_task
    import json
    
    task = get_write_task(
        topic=topic,
        research_draft=draft,
        financial_data=json.dumps(financial_data, indent=2),
        verification_report=json.dumps(verification, indent=2),
        user_feedback=feedback
    )
    
    crew = Crew(
        agents=[writer],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )
    
    result = crew.kickoff()
    new_logs.append("🏁 **[Writer Agent]** Synthesis complete. Final market report compiled.")
    
    return {
        "final_report": str(result.raw),
        "logs": new_logs
    }

# -----------------------------------------------------------------------------
# 3. LangGraph Workflow Compilation
# -----------------------------------------------------------------------------
workflow = StateGraph(SwarmState)

# Add Node mapping
workflow.add_node("research", research_node)
workflow.add_node("analyze", analysis_node)
workflow.add_node("writer", writer_node)

# Set up flow edges
workflow.add_edge(START, "research")
workflow.add_edge("research", "analyze")
workflow.add_edge("analyze", "writer")
workflow.add_edge("writer", END)

# Set checkpointer for State preservation & human gate interruption
checkpointer = MemorySaver()
app = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["writer"]
)
