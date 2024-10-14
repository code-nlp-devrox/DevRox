# app.py

import streamlit as st
import json

# Load Model 1 data
with open('model1_metrics.json', 'r') as f:
    model1_metrics = json.load(f)
with open('model1_descriptions.json', 'r') as f:
    model1_descriptions = json.load(f)

# Load Model 2 data
with open('model2_metrics.json', 'r') as f:
    model2_metrics = json.load(f)
with open('model2_descriptions.json', 'r') as f:
    model2_descriptions = json.load(f)

st.title('Code Contribution Analysis')

# Model 1
st.header('Model 1: Current Codebase Analysis')
for contributor in model1_metrics:
    st.subheader(f"Contributor: {contributor}")
    metrics = model1_metrics[contributor]
    descriptions = model1_descriptions.get(contributor, {})
    st.write(f"Composite Impact Score: {metrics['composite_score']:.2f}")
    st.write(f"Structural Importance: {metrics['structural_importance']:.2f}")
    st.write(f"Code Quality: {metrics['code_quality']:.2f}")
    st.write(f"Semantic Importance: {metrics['semantic_importance']:.2f}")
    st.write(f"Total Contribution Weight: {metrics['total_contribution_weight']:.2f}")
    st.markdown("**High-Level Description:**")
    st.write(descriptions.get('high_level_description', 'N/A'))
    st.markdown("**Low-Level Description:**")
    st.write(descriptions.get('low_level_description', 'N/A'))
    st.write("---")

# Model 2
st.header('Model 2: Pull Request Analysis')
for contributor in model2_metrics:
    st.subheader(f"Contributor: {contributor}")
    metrics = model2_metrics[contributor]
    descriptions = model2_descriptions.get(contributor, {})
    st.write(f"Average Static Score: {metrics['average_static_score']:.2f}")
    st.write(f"Average LLM Score: {metrics['average_llm_score']:.2f}")
    st.write(f"Average Impact Score: {metrics['average_impact_score']:.2f}")
    st.write(f"Total PRs: {metrics['pr_count']}")
    st.markdown("**High-Level Description:**")
    st.write(descriptions.get('high_level_description', 'N/A'))
    st.markdown("**Low-Level Description:**")
    st.write(descriptions.get('low_level_description', 'N/A'))
    st.write("---")
