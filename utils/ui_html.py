"""HTML card builders that escape all dynamic values before unsafe_allow_html rendering."""

from __future__ import annotations

from utils.security import escape_html


def kpi_card_html(label: object, value: object, sub: object = "") -> str:
    """Render a KPI dashboard card with HTML-escaped label, value, and subtitle."""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{escape_html(label)}</div>'
        f'<div class="kpi-value">{escape_html(value)}</div>'
        f'<div class="kpi-sub">{escape_html(sub)}</div>'
        f"</div>"
    )


def hero_header_html(
    title: object,
    subtitle: object,
    dev_label: object,
    status_text: object,
    is_gpu: bool,
) -> str:
    """Render the page hero header banner with HTML-escaped dynamic metadata."""
    pill_cls = "pill-gpu" if is_gpu else "pill-cpu"
    return f"""
        <div class="hero-header">
            <div>
                <div class="hero-title">{escape_html(title)}</div>
                <div class="hero-desc">{escape_html(subtitle)}</div>
            </div>
            <div style="display:flex; gap:10px; flex-wrap:wrap;">
                <span class="status-pill {pill_cls}">● {escape_html(dev_label)}</span>
                <span class="status-pill pill-active">◉ {escape_html(status_text)}</span>
            </div>
        </div>
        """


def activity_item_html(
    frame_index: object,
    timestamp_sec: float,
    event_type: object,
    message: object,
) -> str:
    """Render a recent activity feed entry with HTML-escaped fields."""
    cls_extra = "activity-crossing" if event_type == "LINE_CROSSING" else ""
    return (
        f'<div class="activity-item {cls_extra}">'
        f'<div class="activity-meta">Frame {escape_html(frame_index)} · {float(timestamp_sec):.2f}s · {escape_html(event_type)}</div>'
        f"<div>{escape_html(message)}</div>"
        f"</div>"
    )
