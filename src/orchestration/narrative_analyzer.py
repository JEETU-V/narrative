"""
Main orchestration module for complete narrative analysis.
Integrates all components into a unified pipeline.
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import all our modules
from .consistency_checker import NarrativeConsistencyChecker
from .dialogue_analyzer import DialogueAnalyzer
from .timeline_validator import TimelineValidator
from .world_rules_extractor import WorldRulesExtractor
from .foreshadowing_detector import ForeshadowingDetector
from .plot_hole_detector import PlotHoleDetector
from .entity_tracker import EntityTracker
from .character_analyzer import CharacterAnalyzer
from .emotion_analyzer import EmotionAnalyzer
from .transformer_custom import NarrativeTransformer
from .multimodal_encoder import MultimodalEncoder

logger = logging.getLogger(__name__)

@dataclass
class AnalysisConfig:
    """Configuration for narrative analysis."""
    enable_consistency_check: bool = True
    enable_dialogue_analysis: bool = True
    enable_timeline_validation: bool = True
    enable_world_rules: bool = True
    enable_foreshadowing: bool = True
    enable_plot_hole: bool = True
    enable_entity_tracking: bool = True
    enable_character_analysis: bool = True
    enable_emotion_analysis: bool = True
    enable_deep_learning: bool = False
    
    # Performance settings
    parallel_processing: bool = True
    max_workers: int = 4
    cache_results: bool = True
    output_format: str = "json"  # json, html, pdf
    
    # Model settings
    model_version: str = "latest"
    confidence_threshold: float = 0.7

@dataclass
class AnalysisResult:
    """Container for complete analysis results."""
    text_hash: str
    text_preview: str
    word_count: int
    character_count: int
    timestamp: datetime
    
    # Analysis results
    consistency: Optional[Dict] = None
    dialogue: Optional[Dict] = None
    timeline: Optional[Dict] = None
    world_rules: Optional[Dict] = None
    foreshadowing: Optional[Dict] = None
    plot_holes: Optional[Dict] = None
    entities: Optional[Dict] = None
    characters: Optional[Dict] = None
    emotions: Optional[Dict] = None
    
    # Integrated insights
    integrated_score: Optional[float] = None
    critical_issues: List[Dict] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    summary: str = ""
    
    # Metadata
    processing_time: float = 0.0
    config_used: Dict = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

class NarrativeAnalyzer:
    """
    Main orchestrator for narrative analysis.
    Coordinates all analysis components.
    """
    
    def __init__(self, config: Optional[AnalysisConfig] = None):
        self.config = config or AnalysisConfig()
        self.components = {}
        self.results_cache = {}
        
        # Initialize components based on config
        self._initialize_components()
        
        # Thread pool for parallel processing
        if self.config.parallel_processing:
            self.executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        
        logger.info("NarrativeAnalyzer initialized")
    
    def _initialize_components(self):
        """Initialize analysis components based on configuration."""
        try:
            if self.config.enable_consistency_check:
                self.components['consistency'] = NarrativeConsistencyChecker()
            
            if self.config.enable_dialogue_analysis:
                self.components['dialogue'] = DialogueAnalyzer()
            
            if self.config.enable_timeline_validation:
                self.components['timeline'] = TimelineValidator()
            
            if self.config.enable_world_rules:
                self.components['world_rules'] = WorldRulesExtractor()
            
            if self.config.enable_foreshadowing:
                self.components['foreshadowing'] = ForeshadowingDetector()
            
            if self.config.enable_plot_hole:
                self.components['plot_hole'] = PlotHoleDetector()
            
            if self.config.enable_entity_tracking:
                self.components['entity_tracker'] = EntityTracker()
            
            if self.config.enable_character_analysis:
                self.components['character'] = CharacterAnalyzer()
            
            if self.config.enable_emotion_analysis:
                self.components['emotion'] = EmotionAnalyzer()
            
            if self.config.enable_deep_learning:
                # Initialize deep learning models
                self.components['transformer'] = NarrativeTransformer()
                self.components['multimodal'] = MultimodalEncoder()
            
            logger.info(f"Initialized {len(self.components)} analysis components")
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    async def analyze(self, text: str, config_override: Optional[Dict] = None) -> AnalysisResult:
        """
        Perform complete narrative analysis.
        
        Args:
            text: Narrative text to analyze
            config_override: Optional configuration overrides
        
        Returns:
            Complete analysis results
        """
        start_time = datetime.now()
        
        # Generate text hash for caching
        import hashlib
        text_hash = hashlib.md5(text.encode()).hexdigest()
        
        # Check cache
        if self.config.cache_results and text_hash in self.results_cache:
            logger.info(f"Returning cached results for text hash: {text_hash}")
            return self.results_cache[text_hash]
        
        # Create result container
        result = AnalysisResult(
            text_hash=text_hash,
            text_preview=text[:200] + "..." if len(text) > 200 else text,
            word_count=len(text.split()),
            character_count=len(text),
            timestamp=datetime.now(),
            config_used=self.config.__dict__
        )
        
        try:
            # Run analyses
            analysis_results = await self._run_analyses(text, config_override)
            
            # Store individual results
            for key, value in analysis_results.items():
                setattr(result, key, value)
            
            # Generate integrated insights
            await self._generate_integrated_insights(result, analysis_results)
            
            # Calculate overall score
            result.integrated_score = self._calculate_overall_score(result)
            
            # Generate summary
            result.summary = self._generate_summary(result)
            
            # Calculate processing time
            result.processing_time = (datetime.now() - start_time).total_seconds()
            
            # Cache result
            if self.config.cache_results:
                self.results_cache[text_hash] = result
                # Limit cache size
                if len(self.results_cache) > 100:
                    self.results_cache.pop(next(iter(self.results_cache)))
            
            logger.info(f"Analysis completed in {result.processing_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            result.errors.append(str(e))
            return result
    
    async def _run_analyses(self, text: str, config_override: Optional[Dict]) -> Dict[str, Any]:
        """Run all configured analyses."""
        results = {}
        
        if self.config.parallel_processing:
            # Run analyses in parallel
            futures = {}
            for name, component in self.components.items():
                future = self.executor.submit(self._run_single_analysis, name, component, text)
                futures[future] = name
            
            # Collect results
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as e:
                    logger.error(f"Analysis {name} failed: {e}")
                    results[name] = {"error": str(e)}
        else:
            # Run analyses sequentially
            for name, component in self.components.items():
                try:
                    results[name] = self._run_single_analysis(name, component, text)
                except Exception as e:
                    logger.error(f"Analysis {name} failed: {e}")
                    results[name] = {"error": str(e)}
        
        return results
    
    def _run_single_analysis(self, name: str, component: Any, text: str) -> Any:
        """Run a single analysis component."""
        logger.info(f"Running {name} analysis...")
        
        if name == 'consistency':
            return component.check_consistency(text)
        
        elif name == 'dialogue':
            # Extract and analyze dialogue
            dialogue = self._extract_dialogue(text)
            return component.analyze_dialogue(dialogue) if dialogue else {"error": "No dialogue found"}
        
        elif name == 'timeline':
            expressions = component.extract_temporal_expressions(text)
            consistency = component.check_consistency()
            return {
                "expressions": expressions,
                "consistency": consistency
            }
        
        elif name == 'world_rules':
            rules = component.extract_rules_from_text(text)
            violations = component.validate_text_against_rules(text)
            return {
                "rules": rules,
                "violations": violations
            }
        
        elif name == 'foreshadowing':
            instances = component.detect_foreshadowing(text)
            report = component.generate_report(text)
            return {
                "instances": instances,
                "report": report
            }
        
        elif name == 'plot_hole':
            return component.analyze_plot(text)
        
        elif name == 'entity_tracker':
            return component.extract_entities(text)
        
        elif name == 'character':
            return component.analyze_characters(text)
        
        elif name == 'emotion':
            return component.analyze_emotions(text)
        
        elif name == 'transformer':
            # Would need proper tokenization
            return {"message": "Transformer analysis requires tokenized input"}
        
        else:
            return {"error": f"Unknown component: {name}"}
    
    def _extract_dialogue(self, text: str) -> List[Dict]:
        """Extract dialogue from text."""
        # Simplified extraction - in production, use proper dialogue extractor
        import re
        
        dialogue = []
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Look for quoted text
            quote_matches = re.findall(r'"([^"]*)"', line)
            if quote_matches:
                for quote in quote_matches:
                    if len(quote.split()) > 1:  # More than one word
                        # Try to find speaker
                        speaker = "Unknown"
                        if i > 0 and ':' in lines[i-1]:
                            potential_speaker = lines[i-1].split(':')[0].strip()
                            if len(potential_speaker.split()) <= 3:
                                speaker = potential_speaker
                        
                        dialogue.append({
                            "speaker": speaker,
                            "text": quote,
                            "turn_index": i
                        })
        
        return dialogue
    
    async def _generate_integrated_insights(self, result: AnalysisResult, 
                                          analysis_results: Dict[str, Any]):
        """Generate integrated insights from all analyses."""
        critical_issues = []
        recommendations = []
        
        # Check for critical plot holes
        if 'plot_hole' in analysis_results:
            plot_data = analysis_results['plot_hole']
            if 'plot_holes' in plot_data:
                for hole in plot_data['plot_holes']:
                    if hole.get('severity') in ['critical', 'high']:
                        critical_issues.append({
                            "type": "plot_hole",
                            "severity": hole.get('severity'),
                            "description": hole.get('description', 'Unknown'),
                            "suggestions": hole.get('suggested_fixes', [])
                        })
        
        # Check for timeline inconsistencies
        if 'timeline' in analysis_results:
            timeline_data = analysis_results['timeline']
            if 'consistency' in timeline_data:
                consistency = timeline_data['consistency']
                if not consistency.get('is_consistent', True):
                    critical_issues.append({
                        "type": "timeline_inconsistency",
                        "severity": "high",
                        "description": "Timeline contains contradictions",
                        "suggestions": ["Review temporal expressions", "Establish clear timeline"]
                    })
        
        # Check for character inconsistencies
        if 'dialogue' in analysis_results:
            dialogue_data = analysis_results['dialogue']
            if 'character_consistency' in dialogue_data:
                for char, score in dialogue_data['character_consistency'].items():
                    if score < 0.6:
                        recommendations.append(
                            f"Character '{char}' shows inconsistent speaking style (score: {score:.2f})"
                        )
        
        # Generate recommendations based on world rules
        if 'world_rules' in analysis_results:
            world_data = analysis_results['world_rules']
            if 'violations' in world_data and world_data['violations']:
                count = len(world_data['violations'])
                recommendations.append(
                    f"Found {count} world rule violation(s). Review consistency with established rules."
                )
        
        # Check for insufficient foreshadowing
        if 'foreshadowing' in analysis_results:
            foreshadow_data = analysis_results['foreshadowing']
            if 'report' in foreshadow_data:
                report = foreshadow_data['report']
                if 'summary' in report:
                    summary = report['summary']
                    if summary.get('total_foreshadowing_instances', 0) < 3:
                        recommendations.append(
                            "Consider adding more foreshadowing to build narrative tension"
                        )
        
        result.critical_issues = critical_issues
        result.recommendations = recommendations
    
    def _calculate_overall_score(self, result: AnalysisResult) -> float:
        """Calculate overall narrative quality score."""
        scores = []
        weights = []
        
        # Consistency score
        if result.consistency and 'overall_score' in result.consistency:
            scores.append(result.consistency['overall_score'])
            weights.append(0.25)
        
        # Dialogue consistency score
        if result.dialogue and 'scores' in result.dialogue:
            if 'overall_consistency' in result.dialogue['scores']:
                scores.append(result.dialogue['scores']['overall_consistency'])
                weights.append(0.15)
        
        # Plot health score
        if result.plot_holes and 'health_score' in result.plot_holes:
            scores.append(result.plot_holes['health_score'])
            weights.append(0.20)
        
        # Penalize for critical issues
        issue_penalty = len(result.critical_issues) * 0.1
        if issue_penalty > 0.5:
            issue_penalty = 0.5  # Cap penalty
        
        # Calculate weighted average
        if scores and weights:
            weighted_sum = sum(s * w for s, w in zip(scores, weights))
            total_weight = sum(weights)
            base_score = weighted_sum / total_weight if total_weight > 0 else 0
        else:
            base_score = 0.7  # Default
        
        final_score = max(0, min(1, base_score - issue_penalty))
        
        return final_score
    
    def _generate_summary(self, result: AnalysisResult) -> str:
        """Generate human-readable summary."""
        parts = []
        
        # Overall assessment
        if result.integrated_score:
            score_percent = result.integrated_score * 100
            if score_percent >= 80:
                parts.append("Overall narrative quality: Excellent")
            elif score_percent >= 60:
                parts.append("Overall narrative quality: Good")
            elif score_percent >= 40:
                parts.append("Overall narrative quality: Fair")
            else:
                parts.append("Overall narrative quality: Needs significant work")
        
        # Critical issues
        if result.critical_issues:
            parts.append(f"Found {len(result.critical_issues)} critical issue(s) that need immediate attention.")
        
        # Key strengths
        strengths = []
        if result.consistency and result.consistency.get('overall_score', 0) > 0.8:
            strengths.append("strong consistency")
        
        if result.plot_holes and result.plot_holes.get('health_score', 0) > 0.8:
            strengths.append("solid plot structure")
        
        if result.foreshadowing and 'report' in result.foreshadowing:
            report = result.foreshadowing['report']
            if report.get('summary', {}).get('total_foreshadowing_instances', 0) >= 3:
                strengths.append("effective foreshadowing")
        
        if strengths:
            parts.append(f"Key strengths: {', '.join(strengths)}.")
        
        # Recommendations
        if result.recommendations:
            parts.append("Recommendations:")
            for i, rec in enumerate(result.recommendations[:5], 1):  # Limit to 5
                parts.append(f"{i}. {rec}")
        
        return "\n".join(parts)
    
    def export_results(self, result: AnalysisResult, format: str = "json") -> Any:
        """Export analysis results in specified format."""
        if format == "json":
            return self._export_json(result)
        elif format == "html":
            return self._export_html(result)
        elif format == "pdf":
            return self._export_pdf(result)
        elif format == "markdown":
            return self._export_markdown(result)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _export_json(self, result: AnalysisResult) -> str:
        """Export results as JSON."""
        import json
        
        # Convert dataclass to dict
        result_dict = self._result_to_dict(result)
        
        return json.dumps(result_dict, indent=2, default=str)
    
    def _export_html(self, result: AnalysisResult) -> str:
        """Export results as HTML report."""
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Narrative Analysis Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .header { background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }
                .score { font-size: 48px; font-weight: bold; color: #3498db; }
                .section { margin: 30px 0; padding: 20px; border-left: 4px solid #3498db; background: #f8f9fa; }
                .issue { background: #ffeaa7; padding: 10px; margin: 5px 0; border-radius: 3px; }
                .recommendation { background: #d1f7c4; padding: 10px; margin: 5px 0; border-radius: 3px; }
                table { width: 100%; border-collapse: collapse; margin: 10px 0; }
                th, td { padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }
                th { background: #f2f2f2; }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Narrative Analysis Report</h1>
                <p>Generated: {{timestamp}}</p>
                <p>Text length: {{word_count}} words, {{character_count}} characters</p>
            </div>
            
            <div class="section">
                <h2>Overall Score</h2>
                <div class="score">{{score_percent}}%</div>
                <p>{{summary}}</p>
            </div>
            
            {% if critical_issues %}
            <div class="section">
                <h2>Critical Issues</h2>
                {% for issue in critical_issues %}
                <div class="issue">
                    <strong>{{issue.type}} ({{issue.severity}})</strong><br>
                    {{issue.description}}<br>
                    <em>Suggestions: {{issue.suggestions|join(', ')}}</em>
                </div>
                {% endfor %}
            </div>
            {% endif %}
            
            {% if recommendations %}
            <div class="section">
                <h2>Recommendations</h2>
                {% for rec in recommendations %}
                <div class="recommendation">{{loop.index}}. {{rec}}</div>
                {% endfor %}
            </div>
            {% endif %}
            
            <div class="section">
                <h2>Detailed Analysis</h2>
                <table>
                    <tr><th>Component</th><th>Status</th><th>Score</th></tr>
                    {% for component, data in components.items() %}
                    <tr>
                        <td>{{component}}</td>
                        <td>{% if data %}Complete{% else %}Not run{% endif %}</td>
                        <td>
                            {% if component == 'consistency' and data and 'overall_score' in data %}
                                {{(data.overall_score * 100)|round(1)}}%
                            {% elif component == 'plot_holes' and data and 'health_score' in data %}
                                {{(data.health_score * 100)|round(1)}}%
                            {% else %}
                                N/A
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </table>
            </div>
            
            <div class="section">
                <h2>Text Preview</h2>
                <blockquote>{{text_preview}}</blockquote>
            </div>
        </body>
        </html>
        """
        
        # Fill template
        from jinja2 import Template
        
        template = Template(html_template)
        
        result_dict = self._result_to_dict(result)
        
        # Prepare data for template
        template_data = {
            "timestamp": result.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "word_count": result.word_count,
            "character_count": result.character_count,
            "score_percent": round((result.integrated_score or 0) * 100, 1),
            "summary": result.summary,
            "critical_issues": result.critical_issues,
            "recommendations": result.recommendations,
            "text_preview": result.text_preview,
            "components": {
                "consistency": result.consistency,
                "dialogue": result.dialogue,
                "timeline": result.timeline,
                "world_rules": result.world_rules,
                "foreshadowing": result.foreshadowing,
                "plot_holes": result.plot_holes,
                "entities": result.entities,
                "characters": result.characters,
                "emotions": result.emotions
            }
        }
        
        return template.render(**template_data)
    
    def _export_pdf(self, result: AnalysisResult) -> bytes:
        """Export results as PDF."""
        # Create HTML first, then convert to PDF
        html_content = self._export_html(result)
        
        # Use weasyprint or similar for PDF generation
        try:
            from weasyprint import HTML
            import io
            
            pdf_bytes = HTML(string=html_content).write_pdf()
            return pdf_bytes
            
        except ImportError:
            # Fallback to simple PDF
            from fpdf import FPDF
            import io
            
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            
            # Add content
            pdf.cell(200, 10, txt="Narrative Analysis Report", ln=1, align='C')
            pdf.ln(10)
            
            pdf.cell(200, 10, txt=f"Score: {(result.integrated_score or 0) * 100:.1f}%", ln=1)
            pdf.ln(5)
            
            pdf.multi_cell(0, 10, txt=result.summary)
            pdf.ln(10)
            
            # Convert to bytes
            output = io.BytesIO()
            pdf.output(output)
            return output.getvalue()
    
    def _export_markdown(self, result: AnalysisResult) -> str:
        """Export results as Markdown."""
        lines = []
        
        lines.append(f"# Narrative Analysis Report")
        lines.append(f"*Generated: {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append(f"*Text: {result.word_count} words, {result.character_count} characters*")
        lines.append("")
        
        lines.append(f"## Overall Score: {(result.integrated_score or 0) * 100:.1f}%")
        lines.append("")
        lines.append(result.summary)
        lines.append("")
        
        if result.critical_issues:
            lines.append("## Critical Issues")
            lines.append("")
            for issue in result.critical_issues:
                lines.append(f"### {issue['type'].replace('_', ' ').title()} ({issue['severity']})")
                lines.append(f"{issue['description']}")
                lines.append(f"*Suggestions:* {', '.join(issue.get('suggestions', []))}")
                lines.append("")
        
        if result.recommendations:
            lines.append("## Recommendations")
            lines.append("")
            for i, rec in enumerate(result.recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")
        
        lines.append("## Text Preview")
        lines.append("")
        lines.append(f"> {result.text_preview}")
        
        return "\n".join(lines)
    
    def _result_to_dict(self, result: AnalysisResult) -> Dict:
        """Convert AnalysisResult to dictionary."""
        import dataclasses
        
        result_dict = dataclasses.asdict(result)
        
        # Convert datetime to string
        if isinstance(result_dict['timestamp'], datetime):
            result_dict['timestamp'] = result_dict['timestamp'].isoformat()
        
        return result_dict
    
    def clear_cache(self):
        """Clear the results cache."""
        self.results_cache.clear()
        logger.info("Results cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get analyzer statistics."""
        return {
            "components_loaded": list(self.components.keys()),
            "cache_size": len(self.results_cache),
            "config": self.config.__dict__
        }

# Example usage
async def main_example():
    """Example of using the NarrativeAnalyzer."""
    # Sample text
    text = """
    Chapter 1: The Beginning
    
    "I don't trust him," Sarah whispered to Mark as they entered the old mansion. 
    The year was 1923, and the house had stood empty for decades.
    
    "Don't be ridiculous," Mark replied. "He's just an old man."
    
    But Sarah knew better. She had dreamed of this moment for weeks - a stormy night, 
    a mansion on a hill, and a secret that could change everything.
    
    As they walked through the dusty corridors, Sarah noticed something strange. 
    All the portraits were facing the wall. It was as if someone didn't want them to see.
    
    Suddenly, a door creaked open. "Welcome," said a voice from the shadows. 
    "I've been expecting you."
    """
    
    # Configure analyzer
    config = AnalysisConfig(
        enable_consistency_check=True,
        enable_dialogue_analysis=True,
        enable_timeline_validation=True,
        enable_foreshadowing=True,
        enable_plot_hole=True,
        parallel_processing=True
    )
    
    # Create analyzer
    analyzer = NarrativeAnalyzer(config)
    
    # Run analysis
    print("Analyzing narrative...")
    result = await analyzer.analyze(text)
    
    # Print summary
    print(f"\nOverall Score: {(result.integrated_score or 0) * 100:.1f}%")
    print(f"\nSummary:\n{result.summary}")
    
    # Export results
    json_report = analyzer.export_results(result, "json")
    
    # Save to file
    with open("analysis_report.json", "w") as f:
        f.write(json_report)
    
    print("\nDetailed report saved to analysis_report.json")
    
    return result

if __name__ == "__main__":
    # Run example
    asyncio.run(main_example())