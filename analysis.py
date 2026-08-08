import csv
import math
import os

DATA_FILE = "nogo_task_raw_data.csv"
OUTPUT_FILE = "ols_plot.html"


def load_data():
    if os.path.exists(DATA_FILE):
        print(f"Loaded data from {DATA_FILE}")
        with open(DATA_FILE, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("The CSV file is empty.")

        trial_col = None
        rt_col = None
        for name in rows[0].keys():
            lowered = name.strip().lower()
            if lowered == "trial":
                trial_col = name
            elif lowered in {"reaction_time_ms", "reaction_time"}:
                rt_col = name

        if trial_col is None or rt_col is None:
            raise ValueError("The CSV does not contain the expected trial/reaction-time columns.")

        data = []
        for row in rows:
            try:
                x = float(row[trial_col])
                y = float(row[rt_col])
            except (TypeError, ValueError):
                continue
            if y > 0:
                data.append((x, y))
        return data

    print("No CSV export found. Using built-in fallback data instead.")
    return [
        (1, 420), (2, 445), (3, 410), (4, 435), (5, 380),
        (6, 395), (7, 370), (8, 410), (9, 340), (10, 365),
        (11, 350), (12, 330), (13, 310), (14, 295), (15, 325),
    ]


def fit_ols(data):
    if len(data) < 3:
        raise ValueError("Not enough valid data points for regression.")

    xs = [x for x, _ in data]
    ys = [y for _, y in data]

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)

    numerator = sum((x - x_mean) * (y - y_mean) for x, y in data)
    denominator = sum((x - x_mean) * (x - x_mean) for x, _ in data)

    if denominator == 0:
        raise ValueError("The trial values do not vary enough for an OLS fit.")

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    r_squared = 1 - sum((y - (intercept + slope * x)) ** 2 for x, y in data) / sum((y - y_mean) ** 2 for _, y in data)

    return slope, intercept, r_squared


def build_html(data, slope, intercept, r_squared):
    xs = [x for x, _ in data]
    ys = [y for _, y in data]

    width = 700
    height = 400
    margin = 60

    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)

    x_pad = max(1, (max_x - min_x) * 0.08)
    y_pad = max(10, (max_y - min_y) * 0.08)

    plot_min_x = min_x - x_pad
    plot_max_x = max_x + x_pad
    plot_min_y = min_y - y_pad
    plot_max_y = max_y + y_pad

    def to_svg_point(x, y):
        px = margin + (x - plot_min_x) / (plot_max_x - plot_min_x) * (width - 2 * margin)
        py = height - margin - (y - plot_min_y) / (plot_max_y - plot_min_y) * (height - 2 * margin)
        return px, py

    line_x1, line_y1 = to_svg_point(min_x, intercept + slope * min_x)
    line_x2, line_y2 = to_svg_point(max_x, intercept + slope * max_x)

    points = []
    for x, y in data:
        px, py = to_svg_point(x, y)
        points.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#2c3e50" />')

    axes = (
        f'<line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" stroke="#333" stroke-width="1.5" />'
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" stroke="#333" stroke-width="1.5" />'
    )

    regression_line = f'<line x1="{line_x1:.1f}" y1="{line_y1:.1f}" x2="{line_x2:.1f}" y2="{line_y2:.1f}" stroke="#e74c3c" stroke-width="2.5" />'

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>OLS Regression Plot</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; }}
    svg {{ background: white; border: 1px solid #ddd; }}
    .label {{ font-size: 12px; fill: #333; }}
  </style>
</head>
<body>
  <h2>OLS Regression of Reaction Time by Trial Number</h2>
  <p>Equation: y = {intercept:.2f} + {slope:.3f}x &nbsp;&nbsp; R² = {r_squared:.3f}</p>
  <svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">
    {axes}
    {regression_line}
    {''.join(points)}
    <text x="{width/2}" y="{height - 18}" text-anchor="middle" class="label">Trial Number</text>
    <text x="20" y="{height/2}" text-anchor="middle" class="label" transform="rotate(-90 20 {height/2})">Reaction Time (ms)</text>
  </svg>
</body>
</html>'''
    return html


if __name__ == "__main__":
    data = load_data()
    slope, intercept, r_squared = fit_ols(data)
    html = build_html(data, slope, intercept, r_squared)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as handle:
        handle.write(html)
    print(f"Saved chart to {OUTPUT_FILE}")
    print(f"OLS equation: y = {intercept:.2f} + {slope:.3f}x")
    print(f"R² = {r_squared:.3f}")
