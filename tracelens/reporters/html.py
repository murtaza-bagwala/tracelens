"""Self-contained HTML report with inline SVG charts.

Generates a single-file HTML report with:
- Cost vs accuracy scatter plot (inline SVG)
- Ranking table with all metrics
- Per-item drilldown with answer/expected/judge reasoning

No JavaScript frameworks, no external dependencies, no network required.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any


@dataclass
class ReportItem:
    """Data for one item in the per-item drilldown."""

    id: str
    question: str
    expected: str
    actual: str
    passed: bool
    score: float
    judge_reasoning: str = ""
    variant: str = ""
    cost: float = 0.0
    latency_ms: float = 0.0
    tags: list[str] | None = None


@dataclass
class ReportVariant:
    """Aggregate data for one variant."""

    name: str
    success_rate: float
    success_rate_ci: tuple[float, float]
    n_trials: int
    n_successes: int
    cost_per_success: float
    total_cost: float
    avg_latency_ms: float
    is_pareto_optimal: bool = False
    is_mock: bool = False


@dataclass
class ReportData:
    """All data needed to generate the HTML report."""

    title: str
    description: str = ""
    variants: list[ReportVariant] | None = None
    items: list[ReportItem] | None = None
    recommendation: str = ""
    metadata: dict[str, Any] | None = None


def _escape(text: str) -> str:
    """HTML-escape text."""
    return html.escape(str(text))


def _generate_svg_chart(variants: list[ReportVariant], width: int = 500, height: int = 350) -> str:
    """Generate inline SVG scatter plot of cost vs accuracy."""
    if not variants:
        return ""

    # Calculate plot dimensions
    margin = {"top": 40, "right": 40, "bottom": 60, "left": 70}
    plot_width = width - margin["left"] - margin["right"]
    plot_height = height - margin["top"] - margin["bottom"]

    # Get data ranges
    costs = [v.cost_per_success for v in variants if v.cost_per_success > 0]

    if not costs:
        costs = [0.01]  # Default if all costs are zero

    min_sr, max_sr = 0, 1  # Always 0-100% for success rate
    min_cost = 0
    max_cost = max(costs) * 1.2 if costs else 0.01

    def scale_x(sr: float) -> float:
        return margin["left"] + (sr - min_sr) / (max_sr - min_sr) * plot_width

    def scale_y(cost: float) -> float:
        if max_cost == min_cost:
            return margin["top"] + plot_height / 2
        return margin["top"] + plot_height - (cost - min_cost) / (max_cost - min_cost) * plot_height

    # Colors for variants
    colors = ["#2563eb", "#dc2626", "#16a34a", "#ca8a04", "#9333ea", "#0891b2"]

    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="max-width: 100%; height: auto; font-family: system-ui, sans-serif;">',
        # Background
        f'<rect width="{width}" height="{height}" fill="#fafafa"/>',
        # Title
        f'<text x="{width / 2}" y="20" text-anchor="middle" font-size="14" font-weight="bold" fill="#1f2937">'
        f"Success Rate vs Cost per Success</text>",
        # Plot area background
        f'<rect x="{margin["left"]}" y="{margin["top"]}" '
        f'width="{plot_width}" height="{plot_height}" fill="white" stroke="#e5e7eb"/>',
    ]

    # Grid lines
    for i in range(5):
        # Horizontal grid
        y = margin["top"] + i * plot_height / 4
        svg_parts.append(
            f'<line x1="{margin["left"]}" y1="{y}" x2="{margin["left"] + plot_width}" y2="{y}" '
            f'stroke="#e5e7eb" stroke-dasharray="4,4"/>'
        )
        # Y-axis labels
        cost_val = max_cost - i * (max_cost - min_cost) / 4
        svg_parts.append(
            f'<text x="{margin["left"] - 5}" y="{y + 4}" text-anchor="end" font-size="11" fill="#6b7280">'
            f"${cost_val:.4f}</text>"
        )

        # Vertical grid
        x = margin["left"] + i * plot_width / 4
        svg_parts.append(
            f'<line x1="{x}" y1="{margin["top"]}" x2="{x}" y2="{margin["top"] + plot_height}" '
            f'stroke="#e5e7eb" stroke-dasharray="4,4"/>'
        )
        # X-axis labels
        sr_val = min_sr + i * (max_sr - min_sr) / 4
        svg_parts.append(
            f'<text x="{x}" y="{margin["top"] + plot_height + 20}" text-anchor="middle" font-size="11" fill="#6b7280">'
            f"{sr_val:.0%}</text>"
        )

    # Axis labels
    svg_parts.append(
        f'<text x="{margin["left"] + plot_width / 2}" y="{height - 10}" text-anchor="middle" font-size="12" fill="#374151">'
        f"Success Rate</text>"
    )
    svg_parts.append(
        f'<text x="15" y="{margin["top"] + plot_height / 2}" text-anchor="middle" font-size="12" fill="#374151" '
        f'transform="rotate(-90 15 {margin["top"] + plot_height / 2})">Cost per Success ($)</text>'
    )

    # Plot points
    for i, v in enumerate(variants):
        x = scale_x(v.success_rate)
        y = scale_y(v.cost_per_success) if v.cost_per_success > 0 else scale_y(min_cost)
        color = colors[i % len(colors)]
        radius = 8 if v.is_pareto_optimal else 6
        stroke_width = 3 if v.is_pareto_optimal else 1

        # Point
        svg_parts.append(
            f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}" stroke="white" stroke-width="{stroke_width}" '
            f'opacity="0.8"/>'
        )

        # Label
        label_y = y - 12 if y > margin["top"] + 30 else y + 20
        svg_parts.append(
            f'<text x="{x}" y="{label_y}" text-anchor="middle" font-size="10" fill="{color}" font-weight="500">'
            f"{_escape(v.name)}</text>"
        )

        # Pareto optimal marker
        if v.is_pareto_optimal:
            svg_parts.append(
                f'<text x="{x + 10}" y="{y - 10}" font-size="12" fill="{color}">★</text>'
            )

    # Legend
    legend_y = height - 25
    svg_parts.append(
        f'<text x="{width - 100}" y="{legend_y}" font-size="10" fill="#6b7280">'
        f"★ = Pareto optimal</text>"
    )

    svg_parts.append("</svg>")

    return "\n".join(svg_parts)


def _generate_ranking_table(variants: list[ReportVariant]) -> str:
    """Generate HTML ranking table."""
    if not variants:
        return "<p>No variant data available.</p>"

    # Sort by success rate descending
    sorted_variants = sorted(variants, key=lambda v: v.success_rate, reverse=True)

    rows = []
    for i, v in enumerate(sorted_variants, 1):
        pareto_badge = ' <span class="badge pareto">Pareto</span>' if v.is_pareto_optimal else ""
        mock_badge = ' <span class="badge mock">Mock</span>' if v.is_mock else ""

        ci_text = f"({v.success_rate_ci[0]:.0%}-{v.success_rate_ci[1]:.0%})"

        rows.append(f"""
        <tr>
            <td>{i}</td>
            <td><strong>{_escape(v.name)}</strong>{pareto_badge}{mock_badge}</td>
            <td>{v.success_rate:.1%} <span class="ci">{ci_text}</span></td>
            <td>{v.n_successes}/{v.n_trials}</td>
            <td>${v.cost_per_success:.4f}</td>
            <td>${v.total_cost:.4f}</td>
            <td>{v.avg_latency_ms:.0f}ms</td>
        </tr>
        """)

    return f"""
    <table class="ranking-table">
        <thead>
            <tr>
                <th>Rank</th>
                <th>Variant</th>
                <th>Success Rate (95% CI)</th>
                <th>Pass/Total</th>
                <th>Cost/Success</th>
                <th>Total Cost</th>
                <th>Avg Latency</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows)}
        </tbody>
    </table>
    """


def _generate_items_drilldown(items: list[ReportItem]) -> str:
    """Generate per-item drilldown HTML."""
    if not items:
        return "<p>No item-level data available.</p>"

    item_cards = []
    for item in items:
        status_class = "pass" if item.passed else "fail"
        status_text = "PASS" if item.passed else "FAIL"
        tags_html = "".join(f'<span class="tag">{_escape(t)}</span>' for t in (item.tags or []))

        item_cards.append(f"""
        <div class="item-card {status_class}">
            <div class="item-header">
                <span class="item-id">{_escape(item.id)}</span>
                <span class="item-status {status_class}">{status_text}</span>
                <span class="item-score">Score: {item.score:.2f}</span>
                {f'<span class="item-variant">{_escape(item.variant)}</span>' if item.variant else ""}
            </div>
            <div class="item-tags">{tags_html}</div>
            <div class="item-content">
                <div class="field">
                    <label>Question:</label>
                    <p>{_escape(item.question)}</p>
                </div>
                <div class="field">
                    <label>Expected:</label>
                    <p>{_escape(item.expected)}</p>
                </div>
                <div class="field">
                    <label>Actual:</label>
                    <p>{_escape(item.actual)}</p>
                </div>
                {f'<div class="field"><label>Judge Reasoning:</label><p class="reasoning">{_escape(item.judge_reasoning)}</p></div>' if item.judge_reasoning else ""}
            </div>
            <div class="item-meta">
                Cost: ${item.cost:.6f} | Latency: {item.latency_ms:.0f}ms
            </div>
        </div>
        """)

    return f"""
    <div class="items-container">
        {"".join(item_cards)}
    </div>
    """


def generate_html_report(data: ReportData) -> str:
    """Generate a complete self-contained HTML report.

    Args:
        data: ReportData containing all report information

    Returns:
        Complete HTML string
    """
    chart_svg = _generate_svg_chart(data.variants or [])
    ranking_table = _generate_ranking_table(data.variants or [])
    items_drilldown = _generate_items_drilldown(data.items or [])

    # Count pass/fail for summary
    if data.items:
        passed = sum(1 for i in data.items if i.passed)
        total = len(data.items)
        pass_rate = passed / total if total > 0 else 0
    else:
        passed = total = 0
        pass_rate = 0

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{_escape(data.title)}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: system-ui, -apple-system, sans-serif;
            line-height: 1.6;
            color: #1f2937;
            background: #f9fafb;
            padding: 2rem;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{ font-size: 1.75rem; margin-bottom: 0.5rem; color: #111827; }}
        h2 {{ font-size: 1.25rem; margin: 2rem 0 1rem; color: #374151; border-bottom: 2px solid #e5e7eb; padding-bottom: 0.5rem; }}
        .description {{ color: #6b7280; margin-bottom: 1.5rem; }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .summary-card {{
            background: white;
            padding: 1.25rem;
            border-radius: 0.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .summary-card .label {{ font-size: 0.875rem; color: #6b7280; }}
        .summary-card .value {{ font-size: 1.5rem; font-weight: 600; color: #111827; }}
        .recommendation {{
            background: #eff6ff;
            border-left: 4px solid #2563eb;
            padding: 1rem 1.25rem;
            margin: 1.5rem 0;
            border-radius: 0 0.5rem 0.5rem 0;
        }}
        .recommendation strong {{ color: #1e40af; }}
        .chart-container {{
            background: white;
            padding: 1.5rem;
            border-radius: 0.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
        }}
        .ranking-table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 0.5rem;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .ranking-table th, .ranking-table td {{
            padding: 0.75rem 1rem;
            text-align: left;
            border-bottom: 1px solid #e5e7eb;
        }}
        .ranking-table th {{ background: #f9fafb; font-weight: 600; color: #374151; }}
        .ranking-table tr:hover {{ background: #f9fafb; }}
        .ci {{ color: #6b7280; font-size: 0.875rem; }}
        .badge {{
            display: inline-block;
            padding: 0.125rem 0.5rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 500;
            margin-left: 0.5rem;
        }}
        .badge.pareto {{ background: #dcfce7; color: #166534; }}
        .badge.mock {{ background: #fef3c7; color: #92400e; }}
        .items-container {{ display: grid; gap: 1rem; }}
        .item-card {{
            background: white;
            border-radius: 0.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            overflow: hidden;
        }}
        .item-card.pass {{ border-left: 4px solid #16a34a; }}
        .item-card.fail {{ border-left: 4px solid #dc2626; }}
        .item-header {{
            display: flex;
            align-items: center;
            gap: 1rem;
            padding: 0.75rem 1rem;
            background: #f9fafb;
            flex-wrap: wrap;
        }}
        .item-id {{ font-family: monospace; font-weight: 600; }}
        .item-status {{
            padding: 0.125rem 0.5rem;
            border-radius: 0.25rem;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .item-status.pass {{ background: #dcfce7; color: #166534; }}
        .item-status.fail {{ background: #fee2e2; color: #991b1b; }}
        .item-score {{ color: #6b7280; font-size: 0.875rem; }}
        .item-variant {{ color: #6b7280; font-size: 0.875rem; margin-left: auto; }}
        .item-tags {{ padding: 0.5rem 1rem; }}
        .tag {{
            display: inline-block;
            padding: 0.125rem 0.5rem;
            background: #e5e7eb;
            border-radius: 0.25rem;
            font-size: 0.75rem;
            margin-right: 0.5rem;
            margin-bottom: 0.25rem;
        }}
        .item-content {{ padding: 1rem; }}
        .field {{ margin-bottom: 1rem; }}
        .field:last-child {{ margin-bottom: 0; }}
        .field label {{ font-weight: 600; color: #374151; display: block; margin-bottom: 0.25rem; }}
        .field p {{ color: #4b5563; background: #f9fafb; padding: 0.75rem; border-radius: 0.25rem; }}
        .field .reasoning {{ font-style: italic; color: #6b7280; }}
        .item-meta {{
            padding: 0.5rem 1rem;
            background: #f9fafb;
            font-size: 0.875rem;
            color: #6b7280;
        }}
        .footer {{
            margin-top: 3rem;
            padding-top: 1.5rem;
            border-top: 1px solid #e5e7eb;
            color: #6b7280;
            font-size: 0.875rem;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>{_escape(data.title)}</h1>
        {f'<p class="description">{_escape(data.description)}</p>' if data.description else ""}

        <div class="summary-grid">
            <div class="summary-card">
                <div class="label">Total Items</div>
                <div class="value">{total}</div>
            </div>
            <div class="summary-card">
                <div class="label">Pass Rate</div>
                <div class="value">{pass_rate:.1%}</div>
            </div>
            <div class="summary-card">
                <div class="label">Variants Tested</div>
                <div class="value">{len(data.variants or [])}</div>
            </div>
        </div>

        {f'<div class="recommendation"><strong>Recommendation:</strong> {_escape(data.recommendation)}</div>' if data.recommendation else ""}

        {f'<h2>Cost vs Accuracy</h2><div class="chart-container">{chart_svg}</div>' if chart_svg else ""}

        <h2>Variant Ranking</h2>
        {ranking_table}

        <h2>Per-Item Results</h2>
        {items_drilldown}

        <div class="footer">
            Generated by TraceLens
        </div>
    </div>
</body>
</html>
"""


def save_html_report(data: ReportData, path: str) -> None:
    """Generate and save HTML report to file.

    Args:
        data: ReportData containing all report information
        path: Output file path
    """
    html_content = generate_html_report(data)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_content)
