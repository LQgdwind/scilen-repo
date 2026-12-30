"""Structured evidence for the four plotting tools in the SSB benchmark."""

import json
import math
import sys

CHARTS = {
    "BarChart": "bar",
    "LineChart": "line",
    "PieChart": "pie",
    "ScatterPlot": "scatter",
}
MARKER = "\nSCILENS_CHART_V1 "


def _number(value):
    if (
        type(value) not in (int, float)
        or abs(value) > sys.float_info.max
        or not math.isfinite(value)
    ):
        raise ValueError("invalid_chart_number")
    return value


def _text(value):
    if not isinstance(value, str):
        raise TypeError("invalid_chart_text")
    return value


def _items(values):
    if not isinstance(values, list) or not values:
        raise ValueError("empty_or_invalid_chart_series")
    return values


def chart_spec(name, params):
    """Project only rendered fields, applying the renderer's defaults and axis order."""
    if name not in CHARTS:
        raise ValueError("unknown_chart_type")
    data = params["data"]
    spec = {"chart_type": name, "title": _text(params["title"])}
    if name == "ScatterPlot":
        points = []
        for point in _items(data["points"]):
            p = {"x": _number(point["x"]), "y": _number(point["y"])}
            if "label" in point:
                p["label"] = _text(point["label"])
            points.append(p)
        spec["chart_data"] = {"points": points}
    else:
        labels = _items(data["labels"])
        for label in labels:
            if not isinstance(label, str):
                _number(label)

        def series(values):
            if len(_items(values)) != len(labels):
                raise ValueError("chart_length_mismatch")
            return [_number(v) for v in values]

        chart = {"labels": labels}
        if name == "LineChart":
            chart["datasets"] = [
                {"label": _text(row["label"]), "values": series(row["values"])}
                for row in _items(data["datasets"])
            ]
        else:
            chart["values"] = series(data["values"])
            if name == "PieChart" and min(chart["values"]) <= 0:
                raise ValueError("invalid_pie_values")
        spec["chart_data"] = chart

    if name != "PieChart":
        bar = name == "BarChart"
        x = _text(params.get("x_label", "Categories" if bar else "X Axis"))
        y = _text(params.get("y_label", "Values" if bar else "Y Axis"))
        if bar:
            direction = params.get("orientation", "vertical")
            if direction not in ("horizontal", "vertical"):
                raise ValueError("invalid_bar_orientation")
            spec["orientation"] = direction
            if direction == "horizontal":
                x, y = y, x
        spec.update(x_label=x, y_label=y)
    return spec


def visible_output(text):
    """Keep the evidence suffix out of the agent's next model request."""
    if isinstance(text, str) and text.startswith("✓ ") and MARKER in text:
        return text.rsplit(MARKER, 1)[0]
    return text


def _chart_result(name, arguments, output):
    if not isinstance(output, str) or not output:
        raise ValueError("missing_chart_output")
    if output.startswith(
        ("Error:", "Toolbox Runtime Error:", "Async Execution Error:")
    ):
        return {"chart_type": name, "status": "failed"}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    spec = chart_spec(name, arguments)
    header, marker, record = output.rpartition(MARKER)
    if not marker:
        header = output
    # Historical PlotTools outputs contain the title and path, but no JSON.
    lines = header.splitlines()
    if (
        not lines
        or lines[0] != f"✓ {CHARTS[name].upper()} Chart Generated Successfully"
        or f"Title: {spec['title']}\n" not in header
        or "Saved to: " not in header
    ):
        raise ValueError("unconfirmed_chart_render")
    if marker:
        # Python equality conflates booleans and integers. Compare typed JSON.
        actual = json.dumps(json.loads(record), sort_keys=True, allow_nan=False)
        if actual != json.dumps(spec, sort_keys=True, allow_nan=False):
            raise ValueError("chart_arguments_disagree_with_render")
    return {
        **spec,
        "status": "rendered",
        "source": "renderer" if marker else "legacy_call",
    }


def visual_evidence(messages):
    """Match results within a turn by call ID. Preserve call order even for parallel results."""
    observations, charts, pending = [], [], {}
    completed = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            if pending:
                raise ValueError("missing_chart_result")
            calls = msg.get("tool_calls") or []
            completed.clear()
            ids = set()
            for call in calls:
                fn = call["function"]
                key = call.get("id")
                if key and key in ids:
                    raise ValueError("duplicate_call_id")
                ids.add(key)
                if fn["name"] in CHARTS:
                    if not isinstance(key, str) or not key:
                        raise ValueError("missing_chart_call_id")
                    pending[key] = (len(charts), fn)
                    charts.append(None)
        elif role == "tool":
            key = msg.get("tool_call_id")
            output = msg.get("content")
            if key in completed:
                raise ValueError("duplicate_chart_output")
            if key in pending:
                completed.add(key)
                index, fn = pending.pop(key)
                charts[index] = _chart_result(fn["name"], fn.get("arguments"), output)
            elif output:
                if isinstance(output, str) and (
                    MARKER in output
                    or (
                        output.startswith("✓ ")
                        and "Chart Generated Successfully" in output
                    )
                ):
                    raise ValueError("unmatched_chart_output")
                observations.append(output)
    if pending:
        raise ValueError("missing_chart_result")
    return observations, charts
