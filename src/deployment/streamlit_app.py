"""
Interactive Streamlit web dashboard for narrative analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from datetime import datetime
from pathlib import Path
import base64
import tempfile

# Import analysis modules
try:
    from consistency_checker import NarrativeConsistencyChecker
    from dialogue_analyzer import DialogueAnalyzer
    from timeline_validator import TimelineValidator
    from plot_hole_detector import PlotHoleDetector
    from foreshadowing_detector import ForeshadowingDetector
    from model_registry import ModelRegistry
except ImportError as e:
    st.error(f"Failed to import modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Narrative Analysis Dashboard",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .issue-high {
        background-color: #FECACA;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
    }
    .issue-medium {
        background-color: #FDE68A;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
    }
    .issue-low {
        background-color: #D1FAE5;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

class NarrativeAnalysisApp:
    def __init__(self):
        self.initialize_components()
        self.setup_session_state()
    
    def initialize_components(self):
        """Initialize analysis components."""
        try:
            self.checker = NarrativeConsistencyChecker()
            self.dialyzer = DialogueAnalyzer()
            self.timeline = TimelineValidator()
            self.plot_hole = PlotHoleDetector()
            self.foreshadow = ForeshadowingDetector()
            
            # Initialize model registry
            registry_path = Path("models/registry")
            if registry_path.exists():
                self.model_registry = ModelRegistry(registry_path)
            else:
                self.model_registry = None
            
            st.session_state.components_loaded = True
            
        except Exception as e:
            st.error(f"Failed to initialize components: {e}")
            st.session_state.components_loaded = False
    
    def setup_session_state(self):
        """Setup session state variables."""
        if 'analysis_results' not in st.session_state:
            st.session_state.analysis_results = None
        if 'current_text' not in st.session_state:
            st.session_state.current_text = ""
        if 'analysis_history' not in st.session_state:
            st.session_state.analysis_history = []
    
    def run(self):
        """Run the main application."""
        self.render_sidebar()
        self.render_main_content()
    
    def render_sidebar(self):
        """Render sidebar controls."""
        with st.sidebar:
            st.markdown("## 📚 Narrative Analysis")
            st.markdown("---")
            
            # Text input options
            input_method = st.radio(
                "Input Method",
                ["Text Input", "File Upload", "Sample Text"]
            )
            
            text_to_analyze = ""
            
            if input_method == "Text Input":
                text_to_analyze = st.text_area(
                    "Enter narrative text:",
                    height=200,
                    placeholder="Paste your story, dialogue, or narrative text here..."
                )
            
            elif input_method == "File Upload":
                uploaded_file = st.file_uploader(
                    "Upload text file",
                    type=['txt', 'md', 'docx', 'pdf']
                )
                if uploaded_file is not None:
                    text_to_analyze = uploaded_file.getvalue().decode()
            
            else:  # Sample Text
                sample_options = {
                    "Short Story": "The old mansion stood atop the hill, its windows dark and empty. John approached cautiously, the letter from his mysterious uncle clutched in his hand. 'The truth lies within,' it had said.",
                    "Dialogue": '"I don\'t trust him," Sarah whispered. "There\'s something about his eyes."\n\n"Don\'t be ridiculous," Mark replied. "He\'s just shy."\n\n"You always say that," Sarah said, shaking her head. "And you\'re always wrong."',
                    "Fantasy": "In the kingdom of Eldoria, magic flowed like rivers through the land. Elara, the last of the star-touched mages, could feel the ancient power waning. The prophecy spoke of a twilight hour when shadows would consume the light, unless...",
                    "Mystery": "The detective examined the room. The window was locked from the inside, the door bolted. Yet the victim lay dead, a single red rose on his chest. Impossible, yet here it was."
                }
                
                selected_sample = st.selectbox(
                    "Choose sample text:",
                    list(sample_options.keys())
                )
                text_to_analyze = sample_options[selected_sample]
            
            # Analysis options
            st.markdown("### Analysis Options")
            
            analysis_types = st.multiselect(
                "Select analyses to run:",
                ["Consistency", "Dialogue", "Timeline", "Plot Holes", "Foreshadowing", "Full Analysis"],
                default=["Full Analysis"]
            )
            
            # Advanced options
            with st.expander("Advanced Options"):
                confidence_threshold = st.slider(
                    "Confidence Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.7,
                    step=0.1
                )
                
                enable_deep_analysis = st.checkbox("Enable Deep Analysis", value=False)
                include_suggestions = st.checkbox("Include Suggestions", value=True)
            
            # Analyze button
            analyze_button = st.button(
                "🚀 Analyze Narrative",
                type="primary",
                use_container_width=True
            )
            
            if analyze_button and text_to_analyze:
                with st.spinner("Analyzing narrative..."):
                    st.session_state.current_text = text_to_analyze
                    self.perform_analysis(text_to_analyze, analysis_types)
            
            st.markdown("---")
            
            # Model selection
            if self.model_registry:
                st.markdown("### Model Selection")
                models = self.model_registry.list_models()
                if models:
                    model_names = list(set([m['name'] for m in models]))
                    selected_model = st.selectbox("Select Model", model_names)
                    
                    if selected_model:
                        versions = [v for v in self.model_registry._index[selected_model].keys()]
                        selected_version = st.selectbox("Select Version", versions)
            
            # Export options
            st.markdown("### Export Results")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📊 Export as JSON"):
                    self.export_results("json")
            with col2:
                if st.button("📈 Export as CSV"):
                    self.export_results("csv")
    
    def perform_analysis(self, text: str, analysis_types: list):
        """Perform selected analyses on text."""
        results = {
            "text_preview": text[:500] + "..." if len(text) > 500 else text,
            "word_count": len(text.split()),
            "character_count": len(text),
            "analysis_types": analysis_types,
            "timestamp": datetime.now().isoformat()
        }
        
        # Run selected analyses
        if "Full Analysis" in analysis_types or "Consistency" in analysis_types:
            with st.spinner("Checking narrative consistency..."):
                try:
                    consistency_results = self.checker.check_consistency(text)
                    results["consistency"] = consistency_results
                except Exception as e:
                    results["consistency_error"] = str(e)
        
        if "Full Analysis" in analysis_types or "Dialogue" in analysis_types:
            with st.spinner("Analyzing dialogue..."):
                try:
                    # Extract and analyze dialogue
                    dialogue = self.extract_dialogue(text)
                    if dialogue:
                        dialogue_results = self.dialyzer.analyze_dialogue(dialogue)
                        results["dialogue"] = dialogue_results
                except Exception as e:
                    results["dialogue_error"] = str(e)
        
        if "Full Analysis" in analysis_types or "Timeline" in analysis_types:
            with st.spinner("Validating timeline..."):
                try:
                    timeline_expressions = self.timeline.extract_temporal_expressions(text)
                    results["timeline"] = timeline_expressions
                    
                    # Check consistency
                    consistency_check = self.timeline.check_consistency()
                    results["timeline_consistency"] = consistency_check
                except Exception as e:
                    results["timeline_error"] = str(e)
        
        if "Full Analysis" in analysis_types or "Plot Holes" in analysis_types:
            with st.spinner("Detecting plot holes..."):
                try:
                    plot_results = self.plot_hole.analyze_plot(text)
                    results["plot_holes"] = plot_results
                except Exception as e:
                    results["plot_holes_error"] = str(e)
        
        if "Full Analysis" in analysis_types or "Foreshadowing" in analysis_types:
            with st.spinner("Detecting foreshadowing..."):
                try:
                    foreshadow_results = self.foreshadow.detect_foreshadowing(text)
                    results["foreshadowing"] = foreshadow_results
                except Exception as e:
                    results["foreshadowing_error"] = str(e)
        
        # Store results
        st.session_state.analysis_results = results
        
        # Add to history
        st.session_state.analysis_history.append({
            "timestamp": datetime.now().isoformat(),
            "text_preview": text[:100],
            "analyses": analysis_types
        })
    
    def extract_dialogue(self, text: str):
        """Extract dialogue from text (simplified)."""
        # Simple dialogue extraction
        lines = text.split('\n')
        dialogue = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if line.startswith('"') and line.endswith('"'):
                # Try to extract speaker
                speaker = "Unknown"
                if i > 0 and ':' in lines[i-1]:
                    potential_speaker = lines[i-1].split(':')[0].strip()
                    if len(potential_speaker.split()) < 3:  # Probably a name
                        speaker = potential_speaker
                
                dialogue.append({
                    "speaker": speaker,
                    "text": line[1:-1],
                    "turn_index": i
                })
        
        return dialogue
    
    def render_main_content(self):
        """Render main content area."""
        st.markdown("<h1 class='main-header'>Narrative Analysis Dashboard</h1>", unsafe_allow_html=True)
        
        # Show analysis results if available
        if st.session_state.analysis_results:
            self.render_results(st.session_state.analysis_results)
        else:
            self.render_welcome()
    
    def render_welcome(self):
        """Render welcome screen."""
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 2rem;'>
                <h2>📖 Welcome to Narrative Analysis</h2>
                <p>Upload or paste your narrative text to analyze:</p>
                <ul style='text-align: left; display: inline-block;'>
                    <li>✅ Narrative consistency</li>
                    <li>🗣️ Dialogue coherence</li>
                    <li>⏰ Timeline validation</li>
                    <li>🕳️ Plot hole detection</li>
                    <li>🔮 Foreshadowing analysis</li>
                </ul>
                <p><em>Use the sidebar to get started!</em></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Quick stats if we have history
            if st.session_state.analysis_history:
                st.markdown("### Recent Analyses")
                history_df = pd.DataFrame(st.session_state.analysis_history)
                st.dataframe(history_df, use_container_width=True)
    
    def render_results(self, results: dict):
        """Render analysis results."""
        # Summary metrics
        self.render_summary_metrics(results)
        
        # Create tabs for different analyses
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📊 Overview", "✅ Consistency", "🗣️ Dialogue", 
            "⏰ Timeline", "🕳️ Plot Holes", "🔮 Foreshadowing"
        ])
        
        with tab1:
            self.render_overview(results)
        
        with tab2:
            if "consistency" in results:
                self.render_consistency_results(results["consistency"])
            else:
                st.info("No consistency analysis results available.")
        
        with tab3:
            if "dialogue" in results:
                self.render_dialogue_results(results["dialogue"])
            else:
                st.info("No dialogue analysis results available.")
        
        with tab4:
            if "timeline" in results:
                self.render_timeline_results(results["timeline"])
            else:
                st.info("No timeline analysis results available.")
        
        with tab5:
            if "plot_holes" in results:
                self.render_plot_hole_results(results["plot_holes"])
            else:
                st.info("No plot hole analysis results available.")
        
        with tab6:
            if "foreshadowing" in results:
                self.render_foreshadowing_results(results["foreshadowing"])
            else:
                st.info("No foreshadowing analysis results available.")
    
    def render_summary_metrics(self, results: dict):
        """Render summary metrics."""
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Word Count", results.get("word_count", 0))
        
        with col2:
            st.metric("Character Count", results.get("character_count", 0))
        
        with col3:
            # Calculate overall score if available
            overall_score = 0.0
            if "consistency" in results and "overall_score" in results["consistency"]:
                overall_score = results["consistency"]["overall_score"] * 100
            
            st.metric("Consistency Score", f"{overall_score:.1f}%")
        
        with col4:
            # Count issues
            issue_count = 0
            if "plot_holes" in results and "plot_holes" in results["plot_holes"]:
                issue_count += len(results["plot_holes"]["plot_holes"])
            
            st.metric("Issues Found", issue_count)
    
    def render_overview(self, results: dict):
        """Render overview visualization."""
        col1, col2 = st.columns(2)
        
        with col1:
            # Create issue severity chart
            if "plot_holes" in results and "plot_holes" in results["plot_holes"]:
                issues = results["plot_holes"]["plot_holes"]
                if issues:
                    severities = [issue.get("severity", "low") for issue in issues]
                    severity_counts = pd.Series(severities).value_counts()
                    
                    fig = go.Figure(data=[
                        go.Pie(
                            labels=severity_counts.index,
                            values=severity_counts.values,
                            hole=.3
                        )
                    ])
                    fig.update_layout(title="Issue Severity Distribution")
                    st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Timeline visualization
            if "timeline" in results:
                time_data = results["timeline"]
                if "dates" in time_data and time_data["dates"]:
                    dates = [d["value"] for d in time_data["dates"]]
                    date_counts = pd.Series(dates).value_counts().sort_index()
                    
                    fig = go.Figure(data=[
                        go.Scatter(
                            x=date_counts.index,
                            y=date_counts.values,
                            mode='lines+markers'
                        )
                    ])
                    fig.update_layout(
                        title="Temporal References",
                        xaxis_title="Date",
                        yaxis_title="Frequency"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Text preview
        st.markdown("### Text Preview")
        st.text_area("Analyzed Text", results.get("text_preview", ""), height=150)
    
    def render_consistency_results(self, results: dict):
        """Render consistency analysis results."""
        st.markdown("### Narrative Consistency Analysis")
        
        if "overall_score" in results:
            score = results["overall_score"] * 100
            
            # Progress bar for score
            st.progress(score / 100)
            st.markdown(f"**Overall Consistency: {score:.1f}%**")
            
            # Color code based on score
            if score >= 80:
                st.success("✅ Excellent narrative consistency!")
            elif score >= 60:
                st.warning("⚠️ Acceptable consistency with some issues")
            else:
                st.error("❌ Significant consistency issues detected")
        
        # Show specific checks
        if "checks" in results:
            st.markdown("#### Detailed Checks")
            
            checks_df = pd.DataFrame(results["checks"])
            if not checks_df.empty:
                # Format for display
                checks_display = checks_df[["check_type", "passed", "confidence", "details"]]
                st.dataframe(checks_display, use_container_width=True)
        
        # Show issues if any
        if "issues" in results and results["issues"]:
            st.markdown("#### Issues Found")
            
            for issue in results["issues"]:
                severity = issue.get("severity", "low")
                severity_class = f"issue-{severity}"
                
                st.markdown(f"""
                <div class="{severity_class}">
                    <strong>{issue.get('type', 'Unknown')}</strong><br/>
                    {issue.get('description', 'No description')}<br/>
                    <em>Location: {issue.get('location', 'Unknown')}</em>
                </div>
                """, unsafe_allow_html=True)
    
    def render_dialogue_results(self, results: dict):
        """Render dialogue analysis results."""
        st.markdown("### Dialogue Analysis")
        
        if "scores" in results and "overall_consistency" in results["scores"]:
            score = results["scores"]["overall_consistency"] * 100
            st.metric("Dialogue Consistency", f"{score:.1f}%")
        
        # Character voice consistency
        if "character_consistency" in results:
            st.markdown("#### Character Voice Consistency")
            
            chars = list(results["character_consistency"].keys())
            scores = [results["character_consistency"][c] * 100 for c in chars]
            
            fig = go.Figure(data=[
                go.Bar(x=chars, y=scores)
            ])
            fig.update_layout(
                title="Character Voice Consistency",
                yaxis_title="Consistency Score (%)",
                yaxis_range=[0, 100]
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Dialogue issues
        if "issues" in results and results["issues"]:
            st.markdown("#### Dialogue Issues")
            
            for issue in results["issues"]:
                severity = issue.get("severity", "low")
                st.markdown(f"""
                **{severity.upper()}**: {issue.get('type', 'Unknown')}
                - {issue.get('description', 'No description')}
                """)
    
    def render_timeline_results(self, results: dict):
        """Render timeline analysis results."""
        st.markdown("### Timeline Analysis")
        
        # Show extracted temporal expressions
        for category in ["dates", "times", "durations", "relative_times"]:
            if category in results and results[category]:
                st.markdown(f"#### {category.title()}")
                
                items = []
                for item in results[category]:
                    items.append({
                        "Text": item.get("text", ""),
                        "Value": str(item.get("value", "")),
                        "Location": str(item.get("span", ""))
                    })
                
                if items:
                    df = pd.DataFrame(items)
                    st.dataframe(df, use_container_width=True)
        
        # Timeline consistency
        if "timeline_consistency" in st.session_state.analysis_results:
            consistency = st.session_state.analysis_results["timeline_consistency"]
            
            if consistency.get("is_consistent", True):
                st.success("✅ Timeline appears consistent")
            else:
                st.error("❌ Timeline inconsistencies detected")
                
                if "conflicts" in consistency:
                    st.markdown("#### Conflicts")
                    for conflict in consistency["conflicts"]:
                        st.warning(f"{conflict.get('description', 'Unknown conflict')}")
    
    def render_plot_hole_results(self, results: dict):
        """Render plot hole analysis results."""
        st.markdown("### Plot Hole Detection")
        
        if "health_score" in results:
            score = results["health_score"] * 100
            st.metric("Plot Health Score", f"{score:.1f}%")
            
            # Visual gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={'text': "Plot Health"},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "red"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ]
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
        
        # Plot holes
        if "plot_holes" in results and results["plot_holes"]:
            st.markdown(f"#### Found {len(results['plot_holes'])} Potential Plot Holes")
            
            # Group by severity
            holes_by_severity = {}
            for hole in results["plot_holes"]:
                severity = hole.get("severity", "low")
                if severity not in holes_by_severity:
                    holes_by_severity[severity] = []
                holes_by_severity[severity].append(hole)
            
            # Display by severity
            for severity in ["critical", "high", "medium", "low"]:
                if severity in holes_by_severity:
                    st.markdown(f"##### {severity.title()} Severity ({len(holes_by_severity[severity])})")
                    
                    for hole in holes_by_severity[severity]:
                        with st.expander(f"{hole.get('description', 'Unknown')}"):
                            st.write(f"**Type**: {hole.get('hole_type', 'Unknown')}")
                            st.write(f"**Evidence**: {hole.get('evidence', 'No evidence')}")
                            st.write(f"**Suggested Fixes**:")
                            for fix in hole.get("suggested_fixes", []):
                                st.write(f"- {fix}")
    
    def render_foreshadowing_results(self, results: list):
        """Render foreshadowing analysis results."""
        st.markdown("### Foreshadowing Detection")
        
        if not results:
            st.info("No foreshadowing detected.")
            return
        
        st.markdown(f"#### Found {len(results)} Foreshadowing Instances")
        
        # Group by type
        instances_by_type = {}
        for instance in results:
            ftype = instance.get("type", "unknown")
            if ftype not in instances_by_type:
                instances_by_type[ftype] = []
            instances_by_type[ftype].append(instance)
        
        # Display by type
        for ftype, instances in instances_by_type.items():
            st.markdown(f"##### {ftype.title()} ({len(instances)})")
            
            for instance in instances:
                confidence = instance.get("confidence", 0) * 100
                
                with st.expander(f"Confidence: {confidence:.1f}%"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Foreshadowing:**")
                        st.write(instance.get("foreshadowing_text", ""))
                    
                    with col2:
                        st.markdown("**Payoff:**")
                        st.write(instance.get("payoff_text", ""))
                    
                    st.markdown("**Connection:**")
                    st.write(instance.get("explanation", ""))
                    
                    if "symbolic_elements" in instance and instance["symbolic_elements"]:
                        st.markdown(f"**Symbolic Elements:** {', '.join(instance['symbolic_elements'])}")
        
        # Visualization
        if results:
            types = list(instances_by_type.keys())
            counts = [len(instances_by_type[t]) for t in types]
            
            fig = go.Figure(data=[
                go.Bar(x=types, y=counts)
            ])
            fig.update_layout(
                title="Foreshadowing by Type",
                xaxis_title="Type",
                yaxis_title="Count"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def export_results(self, format: str):
        """Export results in specified format."""
        if not st.session_state.analysis_results:
            st.warning("No results to export!")
            return
        
        results = st.session_state.analysis_results
        
        if format == "json":
            # Export as JSON
            json_str = json.dumps(results, indent=2, default=str)
            
            st.download_button(
                label="Download JSON",
                data=json_str,
                file_name=f"narrative_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        elif format == "csv":
            # Export as CSV (flattened)
            import io
            
            # Flatten results
            flattened = self.flatten_dict(results)
            
            # Convert to DataFrame
            df = pd.DataFrame([flattened])
            
            # Convert to CSV
            csv_str = df.to_csv(index=False)
            
            st.download_button(
                label="Download CSV",
                data=csv_str,
                file_name=f"narrative_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    def flatten_dict(self, d: dict, parent_key: str = '', sep: str = '.') -> dict:
        """Flatten a nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(self.flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                # Convert lists to strings for CSV
                items.append((new_key, json.dumps(v)))
            else:
                items.append((new_key, v))
        
        return dict(items)

# Run the application
if __name__ == "__main__":
    app = NarrativeAnalysisApp()
    app.run()