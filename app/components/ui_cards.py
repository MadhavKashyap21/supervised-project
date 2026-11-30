"""
UI Cards and HTML Component Styling — dark-theme premium edition.
"""
from typing import List


def render_score_badge(score_pct: float, label: str = None) -> str:
    """Renders a styled gradient compatibility score banner."""
    if score_pct >= 80:
        gradient = "linear-gradient(135deg, #064E3B, #065F46)"
        border    = "#10B981"
        text_col  = "#6EE7B7"
        icon      = "🏆"
        badge_lbl = label or "HIGH COMPATIBILITY — STRONG MATCH"
    elif score_pct >= 55:
        gradient = "linear-gradient(135deg, #451A03, #78350F)"
        border    = "#F59E0B"
        text_col  = "#FCD34D"
        icon      = "⚡"
        badge_lbl = label or "MODERATE MATCH — UPSKILLING RECOMMENDED"
    else:
        gradient = "linear-gradient(135deg, #450A0A, #7F1D1D)"
        border    = "#EF4444"
        text_col  = "#FCA5A5"
        icon      = "📚"
        badge_lbl = label or "LOW COMPATIBILITY — SIGNIFICANT SKILL GAPS"

    return f"""
    <div style="background:{gradient}; border:1px solid {border}; padding:22px 28px;
                border-radius:14px; text-align:center;
                box-shadow:0 4px 24px rgba(0,0,0,0.5); margin-bottom:12px;">
        <div style="font-size:3.2rem; font-weight:900; color:{text_col}; letter-spacing:-1px; line-height:1;">
            {icon} &nbsp; {score_pct:.1f}%
        </div>
        <div style="margin-top:8px; font-size:0.9rem; font-weight:700;
                    color:{text_col}; letter-spacing:1.5px; opacity:0.85;">
            {badge_lbl}
        </div>
    </div>
    """


def render_skill_pills(skills: List[str], pill_type: str = "matched") -> str:
    """Renders skills as modern pill badges — dark-theme aware."""
    if not skills:
        return '<span style="color:#64748B; font-style:italic; font-size:0.88rem;">None detected in this text</span>'

    styles = {
        "matched": {
            "bg": "#064E3B", "border": "#10B981", "color": "#6EE7B7", "icon": "✓"
        },
        "missing": {
            "bg": "#450A0A", "border": "#EF4444", "color": "#FCA5A5", "icon": "✕"
        },
        "extra": {
            "bg": "#1E1B4B", "border": "#6366F1", "color": "#A5B4FC", "icon": "+"
        },
    }
    s = styles.get(pill_type, styles["extra"])

    pills = []
    for skill in skills:
        pills.append(
            f'<span style="display:inline-block; background:{s["bg"]}; border:1px solid {s["border"]}; '
            f'color:{s["color"]}; padding:4px 13px; margin:3px 3px; border-radius:9999px; '
            f'font-size:0.83rem; font-weight:600; letter-spacing:0.2px;">'
            f'{s["icon"]} {skill}'
            f'</span>'
        )
    return f'<div style="display:flex; flex-wrap:wrap; gap:0px; margin-top:6px;">{"".join(pills)}</div>'


def render_kpi_card(title: str, value: str, subtitle: str = "", color: str = "#3B82F6") -> str:
    """Renders a simple KPI card in a dark style."""
    return f"""
    <div style="background:#1E293B; border:1px solid #334155; border-left:4px solid {color};
                border-radius:12px; padding:18px 20px; height:100%;">
        <div style="color:#94A3B8; font-size:0.78rem; font-weight:600; letter-spacing:0.5px; text-transform:uppercase;">
            {title}
        </div>
        <div style="color:#F1F5F9; font-size:1.9rem; font-weight:800; margin:6px 0 4px 0; color:{color};">
            {value}
        </div>
        <div style="color:#64748B; font-size:0.78rem;">{subtitle}</div>
    </div>
    """
