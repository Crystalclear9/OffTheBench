"""Render signed metric selections into deterministic SVG panels."""

from html import escape


def panels(spec):
    # A flat selection is the short form of a single dot plot.
    if isinstance(spec, list):
        rows = [{"kind": "dot", "series": {"": spec}, "labels": spec}] if spec else []
    else:
        rows = spec["panels"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("Provide at least one plot panel")
    # JSON object keys are strings, including years used as metric names.
    for row in rows:
        if not isinstance(row.get("title", ""), str):
            raise ValueError("Plot title must be a string")
        series = {name: list(map(str, keys)) for name, keys in row["series"].items()}
        yield {**row, "series": series}


def plot_keys(spec):
    keys = []
    for panel in panels(spec):
        labels = panel["labels"]
        if (
            panel["kind"] not in {"dot", "bar", "line"}
            or not labels
            or not panel["series"]
        ):
            raise ValueError("Expected dot, bar or line series with labels")
        for series in panel["series"].values():
            if len(series) != len(labels):
                raise ValueError("Provide one metric per label")
            keys.extend(series)
    return list(dict.fromkeys(keys))


def chart(metrics, spec):
    palette = ["#136c71", "#cf5c36", "#5556a8", "#ae7b18"]
    out = []
    offset = 0
    for panel in panels(spec):
        labels, series, kind = panel["labels"], panel["series"], panel["kind"]
        values = [metrics[k] for row in series.values() for k in row]
        lo, hi = min(values), max(values)
        if kind != "line":
            lo, hi = min(0, lo), max(0, hi)
        scale = (hi - lo) or 1
        width = 680 / len(labels)

        def y(v, low=lo, span=scale):
            return 227 - (v - low) * 152 / span

        out.append(
            f'<g transform="translate(0 {offset})"><text x="22" y="25" font-size="16">{escape(panel.get("title", ""))}</text>'
        )
        for i in range(5):
            v = lo + scale * i / 4
            out.append(
                f'<path d="M82 {y(v)}h680" stroke="#dee6eb"/><text x="12" y="{y(v) + 4}">{v:.4g}</text>'
            )
        for i, label in enumerate(labels):
            x = 82 + (i + 0.5) * width
            out.append(
                f'<text x="{x}" y="249" text-anchor="end" transform="rotate(-25 {x} 249)">{escape(str(label))}</text>'
            )
        for j, (name, keys) in enumerate(series.items()):
            color = palette[j % len(palette)]
            out.append(
                f'<text x="{82 + 675 * j / len(series)}" y="51" fill="{color}">{escape(name)}</text>'
            )
            points = []
            for i, key in enumerate(keys):
                x = 82 + (i + 0.5) * width
                b = 0.7 * width / len(series)
                if kind != "line":
                    x += b * (j - (len(series) - 1) / 2)
                h = y(metrics[key])
                if kind == "bar":
                    shape = f'<rect x="{x - b * 0.43}" y="{min(h, y(0))}" height="{abs(y(0) - h)}" width="{b * 0.86}"'
                else:
                    shape = f'<circle cx="{x}" cy="{h}" r="4"'
                out.append(
                    f'{shape} fill="{color}"><title>{escape(key)} = {metrics[key]:.6g}</title></{"rect" if kind == "bar" else "circle"}>'
                )
                points.append(f"{x},{h}")
            if kind == "line":
                out.append(
                    f'<polyline stroke="{color}" stroke-width="2" fill="none" points="{" ".join(points)}"/>'
                )
        out.append("</g>")
        offset += 330
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{offset}" viewBox="0 0 800 {offset}" font-family="sans-serif" font-size="12" fill="#243447">',
            '<rect width="100%" height="100%" fill="white"/>',
            *out,
            "</svg>",
        ]
    )
