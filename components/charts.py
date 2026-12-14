"""
Plotly Interactive Charts Component for Dashboard, Analytics, and Dataset Testing.
All charts use a consistent Deep Navy / Indigo / Violet / Cyan SaaS color theme.
"""
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "navy": "#1E1B4B",
    "indigo": "#4F46E5",
    "violet": "#7C3AED",
    "cyan": "#06B6D4",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "slate": "#64748B",
}


def _apply_common_layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.02,
            xanchor="left",
            y=0.95,
            font=dict(size=14, color="#1E1B4B", family="Inter, sans-serif")
        ),
        height=height,
        margin=dict(l=24, r=24, t=62, b=30),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, sans-serif", size=11, color="#334155"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#334155")
        )
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont=dict(color="#334155"), title_font=dict(color="#334155"))
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", tickfont=dict(color="#334155"), title_font=dict(color="#334155"))
    return fig


def chart_submission_trend(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """1. Submission Trend chart over date/sequence."""
    df = pd.DataFrame(evaluations)
    if df.empty or "created_at" not in df.columns:
        return _apply_common_layout(go.Figure(), "Submission & Evaluation Trend")

    df["date"] = pd.to_datetime(df["created_at"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
    trend = df.groupby("date", as_index=False).agg(
        submissions=("evaluation_id", "count"),
        avg_score=("final_marks", "mean")
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend["date"],
        y=trend["submissions"],
        mode="lines+markers",
        name="Submissions",
        line=dict(color=PALETTE["indigo"], width=3),
        marker=dict(size=8, color=PALETTE["cyan"]),
        fill="tozeroy",
        fillcolor="rgba(79, 70, 229, 0.12)"
    ))
    return _apply_common_layout(fig, "Submission Trend Over Time")


def chart_question_wise_average(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """2. Question-wise Average Score chart comparing Preliminary AI vs Final Marks."""
    df = pd.DataFrame(evaluations)
    if df.empty:
        return _apply_common_layout(go.Figure(), "Question-Wise Average Marks")

    q_agg = df.groupby("question_id", as_index=False).agg(
        prelim_avg=("preliminary_marks", "mean"),
        final_avg=("final_marks", "mean"),
        max_marks=("maximum_marks", "mean")
    ).sort_values("question_id")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=q_agg["question_id"],
        y=q_agg["prelim_avg"].round(2),
        name="AI Preliminary Avg",
        marker_color=PALETTE["indigo"],
        text=q_agg["prelim_avg"].round(2),
        textposition="auto"
    ))
    fig.add_trace(go.Bar(
        x=q_agg["question_id"],
        y=q_agg["final_avg"].round(2),
        name="Final Supervised Avg",
        marker_color=PALETTE["cyan"],
        text=q_agg["final_avg"].round(2),
        textposition="auto"
    ))
    y_max = max(5.0, float(q_agg["max_marks"].max()), float(q_agg["prelim_avg"].max()), float(q_agg["final_avg"].max()))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, round(y_max * 1.12, 1)], title="Marks"))
    return _apply_common_layout(fig, "Question-Wise Average Score (AI vs Faculty Final)")


def chart_marks_distribution(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """3. Marks Distribution bar chart."""
    df = pd.DataFrame(evaluations)
    if df.empty:
        return _apply_common_layout(go.Figure(), "Marks Distribution")

    max_m = int(max(5, round(float(df["maximum_marks"].max())))) if "maximum_marks" in df.columns else 5
    df["rounded_score"] = df["final_marks"].round().astype(int).clip(lower=0, upper=max_m)
    score_bins = list(range(0, max_m + 1))
    counts = df["rounded_score"].value_counts().reindex(score_bins, fill_value=0).reset_index()
    counts.columns = ["Marks", "Count"]
    counts["Label"] = counts["Marks"].astype(str) + f" / {max_m}"

    base_colors = [PALETTE["red"], "#F97316", PALETTE["amber"], PALETTE["cyan"], PALETTE["indigo"], PALETTE["emerald"]]
    colors_list = [base_colors[min(len(base_colors) - 1, int((m / max(1, max_m)) * (len(base_colors) - 1)))] for m in score_bins]
    fig = go.Figure(go.Bar(
        x=counts["Label"],
        y=counts["Count"],
        marker_color=colors_list,
        text=counts["Count"],
        textposition="auto"
    ))
    fig.update_layout(yaxis_title="Number of Submissions", xaxis_title="Marks Awarded")
    return _apply_common_layout(fig, "Marks Distribution Across Submissions")


def chart_concept_mastery(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """4. Concept Mastery rate by question or concept status."""
    concept_rows = []
    for ev in evaluations:
        qid = ev.get("question_id", "Q?")
        for c in ev.get("concept_results", []):
            concept_rows.append({
                "question_id": qid,
                "concept": c.get("expected_concept", ""),
                "is_covered": 1.0 if c.get("status") == "Covered" else (0.5 if c.get("status") == "Partially Covered" else 0.0)
            })

    if not concept_rows:
        return _apply_common_layout(go.Figure(), "Concept Mastery (%)")

    cdf = pd.DataFrame(concept_rows)
    agg = cdf.groupby("question_id", as_index=False).agg(mastery=("is_covered", lambda s: round(float(s.mean()) * 100.0, 1)))
    agg = agg.sort_values("question_id")

    fig = go.Figure(go.Bar(
        x=agg["mastery"],
        y=agg["question_id"],
        orientation="h",
        marker_color=PALETTE["violet"],
        text=[f"{v}%" for v in agg["mastery"]],
        textposition="auto"
    ))
    fig.update_layout(xaxis=dict(range=[0, 105], title="Concept Mastery (%)"), yaxis_title="Question")
    return _apply_common_layout(fig, "Rubric Concept Mastery by Question (%)")


def chart_student_performance(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """5. Student Performance comparison chart."""
    df = pd.DataFrame(evaluations)
    if df.empty:
        return _apply_common_layout(go.Figure(), "Student Performance Summary")

    s_agg = df.groupby("student_id", as_index=False).agg(
        avg_pct=("percentage", "mean"),
        submissions=("evaluation_id", "count")
    ).sort_values("avg_pct", ascending=False)

    fig = go.Figure(go.Bar(
        x=s_agg["student_id"],
        y=s_agg["avg_pct"].round(1),
        marker_color=PALETTE["indigo"],
        text=[f"{v:.1f}%" for v in s_agg["avg_pct"]],
        textposition="auto"
    ))
    fig.update_layout(yaxis=dict(range=[0, 105], title="Average Score (%)"), xaxis_title="Student ID")
    return _apply_common_layout(fig, "Student Performance (Average Score %)")


def chart_relevance_distribution(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """6. Relevant / Partially relevant / Irrelevant answer distribution donut chart."""
    df = pd.DataFrame(evaluations)
    if df.empty or "answer_relevance" not in df.columns:
        return _apply_common_layout(go.Figure(), "Answer Relevance Classification")

    counts = df["answer_relevance"].value_counts().reset_index()
    counts.columns = ["Category", "Count"]
    color_map = {
        "Relevant": PALETTE["emerald"],
        "Partially relevant": PALETTE["amber"],
        "Irrelevant": PALETTE["red"]
    }
    colors = [color_map.get(cat, PALETTE["indigo"]) for cat in counts["Category"]]

    fig = go.Figure(go.Pie(
        labels=counts["Category"],
        values=counts["Count"],
        hole=0.52,
        marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
        textinfo="label+percent"
    ))
    return _apply_common_layout(fig, "Answer Relevance Distribution")


def chart_confusion_matrix(conf_matrix: Dict[str, Dict[str, int]]) -> go.Figure:
    """Creates a Plotly heatmap for the 3x3 Relevance Category Confusion Matrix."""
    cats = ["Relevant", "Partially relevant", "Irrelevant"]
    z = [[conf_matrix.get(t, {}).get(p, 0) for p in cats] for t in cats]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=[f"Pred: {c}" for c in cats],
        y=[f"True: {c}" for c in cats],
        colorscale=[[0, "#EEF2FF"], [0.5, "#818CF8"], [1.0, "#312E81"]],
        text=z,
        texttemplate="%{text}",
        textfont={"size": 14, "color": "#0F172A"},
        showscale=True
    ))
    fig.update_yaxes(autorange="reversed")
    return _apply_common_layout(fig, "Answer Relevance Classification Confusion Matrix", height=340)


def chart_score_gauge(preliminary_marks: float, maximum_marks: float) -> go.Figure:
    """Creates a radial circular gauge chart for an individual Evaluation Report."""
    pct = round((preliminary_marks / maximum_marks) * 100.0, 1) if maximum_marks > 0 else 0.0
    bar_color = PALETTE["emerald"] if pct >= 75 else (PALETTE["amber"] if pct >= 40 else PALETTE["red"])

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=preliminary_marks,
        number={"suffix": f" / {maximum_marks:g}", "font": {"size": 28, "color": "#1E1B4B"}},
        title={"text": f"Score ({pct}%)", "font": {"size": 13, "color": "#475569"}},
        gauge={
            "axis": {"range": [0, maximum_marks], "tickwidth": 1, "tickcolor": "#94A3B8"},
            "bar": {"color": bar_color, "thickness": 0.65},
            "bgcolor": "#F1F5F9",
            "borderwidth": 0,
            "steps": [
                {"range": [0, maximum_marks * 0.4], "color": "#FEE2E2"},
                {"range": [maximum_marks * 0.4, maximum_marks * 0.75], "color": "#FEF3C7"},
                {"range": [maximum_marks * 0.75, maximum_marks], "color": "#DCFCE7"}
            ]
        }
    ))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=35, b=10), paper_bgcolor="#FFFFFF")
    return fig
