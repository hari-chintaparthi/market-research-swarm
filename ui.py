import streamlit as st
import os
import uuid
import json
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set page configuration for premium styling
st.set_page_config(
    page_title="Collaborative Market Swarm",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
    /* Dark Theme Base Styling */
    .stApp {
        background: radial-gradient(circle at top right, #1a103c, #0d0c18);
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Title Style */
    .swarm-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #9b4dff, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(155, 77, 255, 0.2);
    }
    .swarm-subheader {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Custom Card Style for Logs and HITL */
    .custom-card {
        background: rgba(30, 27, 57, 0.45);
        border: 1px solid rgba(155, 77, 255, 0.15);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border 0.2s ease;
    }
    .custom-card:hover {
        border: 1px solid rgba(155, 77, 255, 0.3);
    }
    
    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 75%;
        font-weight: 700;
        line-height: 1;
        text-align: center;
        white-space: nowrap;
        vertical-align: baseline;
        border-radius: 9999px;
        margin-right: 0.5rem;
    }
    .badge-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-error {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .badge-info {
        background-color: rgba(59, 130, 246, 0.15);
        color: #3b82f6;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    
    /* Logs Panel styling */
    .log-entry {
        padding: 0.6rem 1rem;
        border-left: 3px solid #6366f1;
        background: rgba(99, 102, 241, 0.04);
        margin-bottom: 0.5rem;
        border-radius: 0 8px 8px 0;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Lazy Import of Graph to optimize UI boot time
# -----------------------------------------------------------------------------
def get_graph():
    from graph import app
    return app

# -----------------------------------------------------------------------------
# Initialize Session State
# -----------------------------------------------------------------------------
if "status" not in st.session_state:
    st.session_state.status = "IDLE"
if "logs" not in st.session_state:
    st.session_state.logs = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "graph_state" not in st.session_state:
    st.session_state.graph_state = {}
if "final_report" not in st.session_state:
    st.session_state.final_report = None
if "topic" not in st.session_state:
    st.session_state.topic = ""

# Sidebar Settings
with st.sidebar:
    st.image("https://img.icons8.com/nolan/128/artificial-intelligence.png", width=80)
    st.markdown("### Swarm Controls & Config")
    
    # Groq Key Check
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    if not groq_api_key:
        input_key = st.text_input("Enter Groq API Key:", type="password")
        if input_key:
            os.environ["GROQ_API_KEY"] = input_key
            st.success("API Key set for this session!")
    else:
        st.markdown("<span class='badge badge-success'>Groq Configured</span> Environment Key Active", unsafe_allow_html=True)
    
    # Model configuration status
    model_name = os.getenv("MODEL_NAME", "groq/llama-3.3-70b-specdec")
    st.info(f"**Selected Model:**\n`{model_name}`")
    
    st.markdown("---")
    st.markdown("### Advanced Architecture Settings")
    st.markdown("- **Orchestration**: LangGraph")
    st.markdown("- **Agent Framework**: CrewAI")
    st.markdown("- **Checkpointer**: MemorySaver")
    st.markdown("- **Math Cross-Check**: NumPy Verification")
    
    if st.session_state.thread_id:
        st.caption(f"Thread Session: `{st.session_state.thread_id[:8]}...`")
    
    if st.button("🔄 Clear App Cache / Reset"):
        st.session_state.status = "IDLE"
        st.session_state.logs = []
        st.session_state.thread_id = None
        st.session_state.graph_state = {}
        st.session_state.final_report = None
        st.session_state.topic = ""
        st.rerun()

# Header
st.markdown("<h1 class='swarm-header'>🧠 Multi-Agent Market Research Swarm</h1>", unsafe_allow_html=True)
st.markdown("<p class='swarm-subheader'>Collaborative AI agents performing real-time web search, financial analysis, and mathematical verification</p>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Input Screen (IDLE State)
# -----------------------------------------------------------------------------
if st.session_state.status == "IDLE":
    st.markdown("""
    <div class='custom-card'>
        <h3>🔍 Define Research Objective</h3>
        <p>Input a target market, technology trend, or industry niche. The Multi-Agent swarm will scrape current articles, analyze market trends, run mathematical cross-verification checks, and wait for your review.</p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.form("topic_form"):
        topic = st.text_input(
            "Enter target market/industry topic:", 
            placeholder="e.g., Electric Vehicle Charging Infrastructure in Europe",
            help="Provide a clear geographical and industry focus for best results."
        )
        submit_btn = st.form_submit_button("Launch Swarm Research Swarm 🚀")
        
    if submit_btn:
        if not topic.strip():
            st.warning("Please input a valid market research topic.")
        elif not os.getenv("GROQ_API_KEY") and not "ollama" in model_name.lower():
            st.error("Missing GROQ_API_KEY. Please set it in a `.env` file or provide it in the sidebar.")
        else:
            st.session_state.topic = topic
            st.session_state.status = "RUNNING_STAGE_1"
            st.rerun()

# -----------------------------------------------------------------------------
# Running Stage 1 Logic (Run Researcher + Analyst Nodes)
# -----------------------------------------------------------------------------
if st.session_state.status == "RUNNING_STAGE_1":
    st.info("🤖 Swarm agents are initializing... Generating web search prompts.")
    
    # Container for live streaming logs
    log_container = st.empty()
    
    # Execute graph stage 1
    app = get_graph()
    thread_id = str(uuid.uuid4())
    st.session_state.thread_id = thread_id
    config = {"configurable": {"thread_id": thread_id}}
    
    inputs = {
        "topic": st.session_state.topic,
        "research_draft": "",
        "financial_data": None,
        "verification_report": None,
        "user_feedback": "",
        "final_report": "",
        "logs": []
    }
    
    try:
        with st.spinner("🕵️ Swarm agents are crawling, scraping DDG, and verifying financial details..."):
            # Stream the events
            for event in app.stream(inputs, config):
                # Inspect state values
                state_val = app.get_state(config).values
                st.session_state.logs = state_val.get("logs", [])
                
                # Show running logs dynamically
                with log_container.container():
                    st.markdown("### 📋 Real-time Agent Swarm Operations")
                    for log in st.session_state.logs:
                        st.markdown(f"<div class='log-entry'>{log}</div>", unsafe_allow_html=True)
            
            # Retrieve stage values after pause
            final_state = app.get_state(config)
            st.session_state.graph_state = final_state.values
            st.session_state.status = "AWAITING_HITL"
            st.rerun()
            
    except Exception as e:
        st.error(f"An error occurred during agent swarm operations: {str(e)}")
        if st.button("Reset Swarm"):
            st.session_state.status = "IDLE"
            st.rerun()

# -----------------------------------------------------------------------------
# Interactive Human-in-the-Loop Review Screen
# -----------------------------------------------------------------------------
if st.session_state.status == "AWAITING_HITL":
    st.markdown("### 🔒 Human-in-the-Loop Verification Gate")
    st.markdown("The swarm has paused operations after running Web Search and Financial Parsing. Please inspect the quantitative checks and provide feedback or approval before the Writer compiles the final report.")
    
    state_vals = st.session_state.graph_state
    
    # Setup two columns: Logs & Research Draft on left, Math checks on right
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("#### 🔬 Gathered Market Research")
        
        with st.expander("Show Raw Research Draft"):
            st.markdown(state_vals.get("research_draft", "No research draft generated."))
            
        st.markdown("#### 📋 Swarm Execution Path Logs")
        for log in st.session_state.logs:
            st.markdown(f"<div class='log-entry'>{log}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("#### 🧮 NumPy Analytical Consistency Checker")
        
        financial_data = state_vals.get("financial_data", {})
        verification = state_vals.get("verification_report", {})
        
        # Render Pydantic Extracted values
        st.markdown("**Structured Data Extracted by Analyst:**")
        if financial_data:
            # Format to Table
            years = financial_data.get("years", [])
            sizes = financial_data.get("market_sizes", [])
            
            if years and sizes:
                df = pd.DataFrame({
                    "Year": years,
                    "Market Size (USD Billions)": sizes
                })
                st.dataframe(df, use_container_width=True, hide_index=True)
            
            st.markdown(f"- **Claimed CAGR:** `{financial_data.get('claimed_cagr', 'N/A')}%`")
            st.markdown(f"- **Claimed YoY rates:** `{financial_data.get('claimed_yoy_growth', 'N/A')}`")
        else:
            st.warning("No structured financial data could be parsed.")
            
        st.markdown("---")
        st.markdown("**NumPy Mathematical Verification Status:**")
        
        if verification:
            has_errors = verification.get("has_math_errors", False)
            if has_errors:
                st.markdown("<span class='badge badge-error'>Math Check Failed</span> Calculation inconsistency detected in source reports", unsafe_allow_html=True)
                st.error(verification.get("error_message") or "Calculated CAGR/YoY growth rates do not match reported statistics.")
            else:
                st.markdown("<span class='badge badge-success'>Math Check Verified</span> Claimed metrics match mathematical equations", unsafe_allow_html=True)
                st.success("CAGR and YoY growth rates are mathematically consistent with the yearly market sizes!")
            
            # Show CAGR breakdown
            st.markdown(f"**CAGR Cross-check:**")
            st.markdown(f"- **Analyst Claimed CAGR:** `{verification.get('cagr_claimed')}%` | **NumPy Calculated:** `{verification.get('cagr_calculated')}%` (Diff: `{verification.get('cagr_difference')}%`)")
            
            # YoY Growth Comparison
            yoy_discrepancies = verification.get("yoy_discrepancies", [])
            if yoy_discrepancies:
                st.markdown("**YoY Growth Comparisons by Year:**")
                yoy_df_data = []
                for item in yoy_discrepancies:
                    yoy_df_data.append({
                        "Year": item["year"],
                        "Claimed YoY (%)": item["claimed"],
                        "Calculated YoY (%)": item["calculated"],
                        "Diff (%)": item["difference"],
                        "Consistent": "✅" if item["consistent"] else "❌"
                    })
                st.dataframe(pd.DataFrame(yoy_df_data), use_container_width=True, hide_index=True)
        else:
            st.warning("Verification details not available.")
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Decision Gate UI Block
    st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
    st.markdown("#### 📝 Steer Swarm / Approve Draft")
    feedback_text = st.text_area(
        "Enter constructive feedback or corrections (Optional):", 
        placeholder="e.g., 'Correct the 2024 size to $18.5 Billion as reported by Source X' or 'Summarize drivers with more focus on sustainability issues'",
        help="If you provide feedback, the Writer agent will use it to refine and edit the final report."
    )
    
    col_btn1, col_btn2 = st.columns([1, 1])
    
    with col_btn1:
        approve_btn = st.button("🟢 Approve & Generate Report", use_container_width=True)
    with col_btn2:
        feedback_btn = st.button("🟡 Submit Feedback & Compile", use_container_width=True)
        
    app = get_graph()
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    
    if approve_btn:
        with st.spinner("✍️ Writer agent is creating the executive-ready synthesis report..."):
            # Update state with feedback
            app.update_state(config, {"user_feedback": "Approved as is. Proceed with current findings."}, as_node="analyze")
            # Resume graph
            for event in app.stream(None, config):
                pass
            
            # Get updated state
            final_vals = app.get_state(config).values
            st.session_state.graph_state = final_vals
            st.session_state.logs = final_vals.get("logs", [])
            st.session_state.final_report = final_vals.get("final_report", "")
            st.session_state.status = "COMPLETED"
            st.rerun()
            
    if feedback_btn:
        if not feedback_text.strip():
            st.warning("Please enter some feedback in the text area before clicking 'Submit Feedback'.")
        else:
            with st.spinner("✍️ Writer agent is refining findings and synthesizing report..."):
                # Update state with feedback
                app.update_state(config, {"user_feedback": feedback_text}, as_node="analyze")
                # Resume graph
                for event in app.stream(None, config):
                    pass
                
                # Get updated state
                final_vals = app.get_state(config).values
                st.session_state.graph_state = final_vals
                st.session_state.logs = final_vals.get("logs", [])
                st.session_state.final_report = final_vals.get("final_report", "")
                st.session_state.status = "COMPLETED"
                st.rerun()
                
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Final Presentation Screen (COMPLETED State)
# -----------------------------------------------------------------------------
if st.session_state.status == "COMPLETED":
    st.markdown("### 🏆 Completed Market Intelligence Synthesis")
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("#### 📄 Executive Report Output")
        st.markdown(st.session_state.final_report)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.markdown("#### 📂 Deliverable Manager")
        
        # Download button
        st.download_button(
            label="Download Markdown Report 📥",
            data=st.session_state.final_report,
            file_name=f"market_report_{st.session_state.topic.lower().replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True
        )
        
        st.markdown("#### 📋 Final Swarm Operation Path")
        for log in st.session_state.logs:
            st.markdown(f"<div class='log-entry'>{log}</div>", unsafe_allow_html=True)
            
        if st.button("Start New Research Project 🔄", use_container_width=True):
            st.session_state.status = "IDLE"
            st.session_state.logs = []
            st.session_state.thread_id = None
            st.session_state.graph_state = {}
            st.session_state.final_report = None
            st.session_state.topic = ""
            st.rerun()
            
        st.markdown("</div>", unsafe_allow_html=True)
