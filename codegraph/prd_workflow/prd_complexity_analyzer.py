"""
PRD Project Complexity Analyzer

Analyzes project descriptions to determine complexity and guide interview depth.
"""

import re
from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class ProjectComplexity(Enum):
    SIMPLE = "simple"      # 3-4 interview turns
    MODERATE = "moderate"  # 5-6 interview turns  
    COMPLEX = "complex"    # 7-8 interview turns
    HIGHLY_COMPLEX = "highly_complex"  # 9-10 interview turns


@dataclass
class ComplexityFactors:
    """Factors that contribute to project complexity"""
    integration_count: int = 0          # Number of systems to integrate with
    user_types: int = 1                 # Different user personas
    data_complexity: int = 0            # Complex data structures/flows
    performance_critical: bool = False  # Performance requirements mentioned
    security_critical: bool = False     # Security requirements mentioned
    real_time: bool = False            # Real-time requirements
    scale_requirements: bool = False    # High scale mentioned
    regulatory: bool = False           # Compliance/regulatory needs
    multi_platform: bool = False       # Multiple platforms/devices
    
    @property
    def complexity_score(self) -> int:
        """Calculate overall complexity score"""
        score = 0
        score += min(self.integration_count * 2, 10)  # Max 10 points
        score += min(self.user_types * 1.5, 6)        # Max 6 points
        score += self.data_complexity * 2              # Variable
        score += 3 if self.performance_critical else 0
        score += 3 if self.security_critical else 0
        score += 4 if self.real_time else 0
        score += 3 if self.scale_requirements else 0
        score += 4 if self.regulatory else 0
        score += 2 if self.multi_platform else 0
        return int(score)
    
    def get_complexity_level(self) -> ProjectComplexity:
        """Determine complexity level based on score"""
        score = self.complexity_score
        if score <= 8:
            return ProjectComplexity.SIMPLE
        elif score <= 16:
            return ProjectComplexity.MODERATE
        elif score <= 25:
            return ProjectComplexity.COMPLEX
        else:
            return ProjectComplexity.HIGHLY_COMPLEX


class PRDComplexityAnalyzer:
    """Analyzes project descriptions to determine complexity and interview strategy"""
    
    # Keywords indicating different aspects of complexity
    INTEGRATION_KEYWORDS = [
        "integrate", "api", "external", "third-party", "webhook", "service",
        "database", "authentication", "oauth", "sso", "payment", "email",
        "notification", "messaging", "storage", "cdn", "search", "analytics"
    ]
    
    PERFORMANCE_KEYWORDS = [
        "performance", "latency", "response time", "throughput", "concurrent",
        "scalable", "optimize", "fast", "efficient", "cache", "speed"
    ]
    
    SECURITY_KEYWORDS = [
        "security", "encrypt", "secure", "auth", "permission", "role", "access",
        "token", "certificate", "ssl", "https", "vulnerability", "audit"
    ]
    
    REALTIME_KEYWORDS = [
        "real-time", "realtime", "live", "websocket", "streaming", "push",
        "instant", "synchronous", "immediate", "concurrent editing"
    ]
    
    SCALE_KEYWORDS = [
        "scale", "million", "thousand", "concurrent users", "high volume",
        "distributed", "load balance", "cluster", "shard"
    ]
    
    REGULATORY_KEYWORDS = [
        "compliance", "regulatory", "gdpr", "hipaa", "sox", "pci", "audit",
        "legal", "privacy", "data protection"
    ]
    
    PLATFORM_KEYWORDS = [
        "mobile", "ios", "android", "web", "desktop", "tablet", "responsive",
        "cross-platform", "multi-platform", "native", "pwa"
    ]
    
    def analyze_project(self, project_name: str, project_description: str) -> Tuple[ComplexityFactors, Dict[str, any]]:
        """
        Analyze project to determine complexity factors
        
        Returns:
            Tuple of (ComplexityFactors, additional_context)
        """
        factors = ComplexityFactors()
        context = {
            "focus_areas": [],
            "key_challenges": [],
            "recommended_experts": []
        }
        
        # Combine name and description for analysis
        full_text = f"{project_name} {project_description}".lower()
        
        # Analyze integrations
        integrations = self._count_keyword_matches(full_text, self.INTEGRATION_KEYWORDS)
        factors.integration_count = integrations
        if integrations > 3:
            context["focus_areas"].append("integration_architecture")
            context["key_challenges"].append("managing multiple external dependencies")
        
        # Analyze user complexity
        user_mentions = len(re.findall(r'\b(user|customer|admin|role|persona)\b', full_text))
        factors.user_types = max(1, min(user_mentions // 2, 5))
        if factors.user_types > 2:
            context["focus_areas"].append("user_experience_flows")
            context["recommended_experts"].append("ux_specialist")
        
        # Check performance requirements
        if self._has_keywords(full_text, self.PERFORMANCE_KEYWORDS):
            factors.performance_critical = True
            context["focus_areas"].append("performance_optimization")
            context["key_challenges"].append("meeting performance SLAs")
        
        # Check security requirements
        if self._has_keywords(full_text, self.SECURITY_KEYWORDS):
            factors.security_critical = True
            context["focus_areas"].append("security_architecture")
            context["recommended_experts"].append("security_expert")
        
        # Check real-time requirements
        if self._has_keywords(full_text, self.REALTIME_KEYWORDS):
            factors.real_time = True
            context["focus_areas"].append("real_time_architecture")
            context["key_challenges"].append("handling real-time data synchronization")
        
        # Check scale requirements
        if self._has_keywords(full_text, self.SCALE_KEYWORDS):
            factors.scale_requirements = True
            context["focus_areas"].append("scalability_design")
            context["key_challenges"].append("designing for horizontal scalability")
        
        # Check regulatory requirements
        if self._has_keywords(full_text, self.REGULATORY_KEYWORDS):
            factors.regulatory = True
            context["focus_areas"].append("compliance_requirements")
            context["recommended_experts"].append("compliance_expert")
        
        # Check platform requirements
        platform_count = self._count_keyword_matches(full_text, self.PLATFORM_KEYWORDS)
        if platform_count > 1:
            factors.multi_platform = True
            context["focus_areas"].append("cross_platform_strategy")
        
        # Analyze data complexity
        data_indicators = ["data model", "schema", "migration", "transform", "pipeline", "etl", "queue"]
        factors.data_complexity = self._count_keyword_matches(full_text, data_indicators)
        
        return factors, context
    
    def get_interview_strategy(self, factors: ComplexityFactors, context: Dict[str, any]) -> Dict[str, any]:
        """
        Determine interview strategy based on complexity factors
        
        Returns:
            Dictionary with interview configuration
        """
        complexity_level = factors.get_complexity_level()
        
        # Base turn counts by complexity
        turn_counts = {
            ProjectComplexity.SIMPLE: {"product": 4, "technical": 3},
            ProjectComplexity.MODERATE: {"product": 6, "technical": 5},
            ProjectComplexity.COMPLEX: {"product": 8, "technical": 7},
            ProjectComplexity.HIGHLY_COMPLEX: {"product": 10, "technical": 9}
        }
        
        strategy = {
            "complexity_level": complexity_level.value,
            "complexity_score": factors.complexity_score,
            "turn_counts": turn_counts[complexity_level],
            "focus_areas": context["focus_areas"],
            "adaptive_questions": True,
            "require_deep_dives": len(context["focus_areas"]) > 3,
            "validation_rigor": "high" if complexity_level in [ProjectComplexity.COMPLEX, ProjectComplexity.HIGHLY_COMPLEX] else "standard"
        }
        
        # Add specific interview focus based on factors
        if factors.security_critical or factors.regulatory:
            strategy["additional_validation"] = ["security_review", "compliance_check"]
        
        if factors.real_time or factors.performance_critical:
            strategy["technical_deep_dive"] = ["performance_requirements", "architecture_patterns"]
        
        if factors.integration_count > 3:
            strategy["integration_analysis"] = True
            
        logger.info(f"Interview strategy determined: {strategy}")
        return strategy
    
    def _count_keyword_matches(self, text: str, keywords: List[str]) -> int:
        """Count keyword matches in text"""
        count = 0
        for keyword in keywords:
            count += len(re.findall(rf'\b{keyword}\b', text))
        return count
    
    def _has_keywords(self, text: str, keywords: List[str]) -> bool:
        """Check if text contains any of the keywords"""
        for keyword in keywords:
            if re.search(rf'\b{keyword}\b', text):
                return True
        return False


def analyze_prd_complexity(project_name: str, project_description: str) -> Dict[str, any]:
    """
    Convenience function to analyze PRD complexity
    
    Returns:
        Dictionary with complexity analysis and interview strategy
    """
    analyzer = PRDComplexityAnalyzer()
    factors, context = analyzer.analyze_project(project_name, project_description)
    strategy = analyzer.get_interview_strategy(factors, context)
    
    return {
        "factors": factors,
        "context": context,
        "strategy": strategy,
        "summary": {
            "complexity_level": factors.get_complexity_level().value,
            "complexity_score": factors.complexity_score,
            "recommended_turns": strategy["turn_counts"],
            "focus_areas": context["focus_areas"]
        }
    } 