# Fixora: Figures and Draw.io Diagrams

from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DOCS = ROOT / "docs"

PALETTE = {
    "blue": ("#dae8fc", "#6c8ebf"),
    "green": ("#d5e8d4", "#82b366"),
    "orange": ("#ffe6cc", "#d79b00"),
    "purple": ("#e1d5e7", "#9673a6"),
    "yellow": ("#fff2cc", "#d6b656"),
    "red": ("#f8cecc", "#b85450"),
}
INK = "#23303f"
EDGE = "#5b6b7c"
STYLE = {"float": ("Float32 SGD", "#555555", "o"), "rtn": ("Int8 RTN", "#c0392b", "s"),
         "sr": ("Int8 SR", "#2471a3", "^"), "fixora": ("Fixora", "#1e8449", "D")}


class Diagram:
    def __init__(self, name, width, height, title, subtitle=None):
        self.name, self.W, self.H = name, width, height
        self.title, self.subtitle = title, subtitle
        self.boxes, self.edges, self.legend = {}, [], []

    def box(self, key, x, y, w, h, title, sub, color, badge=None):
        self.boxes[key] = dict(x=x, y=y, w=w, h=h, title=title, sub=sub, color=color, badge=badge)

    def edge(self, src, dst, points, label=None, label_at=None, color=EDGE, dashed=False):
        self.edges.append(dict(src=src, dst=dst, points=points, label=label, label_at=label_at, color=color, dashed=dashed))

    def render(self, path):
        fig = plt.figure(figsize=(self.W / 100, self.H / 100))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W)
        ax.set_ylim(self.H, 0)
        ax.axis("off")
        fig.patch.set_facecolor("white")
        ax.text(self.W / 2, 34, self.title, ha="center", va="center", fontsize=15, weight="bold", color=INK, family="DejaVu Sans")
        if self.subtitle:
            ax.text(self.W / 2, 60, self.subtitle, ha="center", va="center", fontsize=9.5, color="#5a6878", family="DejaVu Sans")

        for e in self.edges:
            pts, ls = e["points"], (0, (5, 3)) if e["dashed"] else "-"
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                ax.plot([x0, x1], [y0, y1], color=e["color"], lw=1.6, ls=ls, solid_capstyle="round", zorder=2)
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            tail = (x1 - (x1 - x0) * 14 / length, y1 - (y1 - y0) * 14 / length)
            ax.add_patch(FancyArrowPatch(tail, (x1, y1), arrowstyle="-|>", mutation_scale=15, lw=1.6, color=e["color"],
                                         shrinkA=0, shrinkB=0, zorder=2))
            if e["label"]:
                lx, ly = e["label_at"]
                ax.text(lx, ly, e["label"], ha="center", va="center", fontsize=8.6, style="italic", color=e["color"],
                        family="DejaVu Sans", zorder=4,
                        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=e["color"], lw=0.8))

        for b in self.boxes.values():
            fill, stroke = PALETTE[b["color"]]
            ax.add_patch(FancyBboxPatch((b["x"] + 3, b["y"] + 4), b["w"], b["h"], boxstyle="round,pad=0,rounding_size=12",
                                        fc="#000000", ec="none", alpha=0.07, zorder=3))
            ax.add_patch(FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"], boxstyle="round,pad=0,rounding_size=12",
                                        fc=fill, ec=stroke, lw=1.8, zorder=3))
            cx = b["x"] + b["w"] / 2
            ax.text(cx, b["y"] + b["h"] * 0.32, b["title"], ha="center", va="center", fontsize=10.2, weight="bold",
                    color=INK, family="DejaVu Sans", zorder=4)
            ax.text(cx, b["y"] + b["h"] * 0.68, b["sub"], ha="center", va="center", fontsize=8.4, color="#3d4b5c",
                    family="DejaVu Sans", linespacing=1.25, zorder=4)
            if b["badge"] is not None:
                ax.add_patch(Circle((b["x"] + 4, b["y"] + 4), 13, fc=stroke, ec="white", lw=1.5, zorder=5))
                ax.text(b["x"] + 4, b["y"] + 4.5, str(b["badge"]), ha="center", va="center", fontsize=8.5, weight="bold",
                        color="white", family="DejaVu Sans", zorder=6)

        if self.legend:
            font = FontProperties(family="DejaVu Sans", size=8.8)
            widths = [TextPath((0, 0), t, prop=font).get_extents().width * 100 / 72 for t, _ in self.legend]
            total = sum(28 + wd for wd in widths) + 34 * (len(widths) - 1)
            x = (self.W - total) / 2
            y = self.H - 30
            for (text, color), wd in zip(self.legend, widths):
                fill, stroke = PALETTE[color]
                ax.add_patch(FancyBboxPatch((x, y - 8), 20, 16, boxstyle="round,pad=0,rounding_size=4", fc=fill, ec=stroke, lw=1.4))
                ax.text(x + 28, y, text, va="center", fontsize=8.8, color=INK, family="DejaVu Sans")
                x += 28 + wd + 34

        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)

    def drawio(self, path):
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        cells.append(f'<mxCell id="title" value="{escape(self.title)}" style="text;html=1;align=center;verticalAlign=middle;'
                     f'fontSize=20;fontStyle=1;fontColor={INK};" vertex="1" parent="1">'
                     f'<mxGeometry x="0" y="14" width="{self.W}" height="40" as="geometry"/></mxCell>')
        if self.subtitle:
            cells.append(f'<mxCell id="subtitle" value="{escape(self.subtitle)}" style="text;html=1;align=center;verticalAlign=middle;'
                         f'fontSize=13;fontColor=#5a6878;" vertex="1" parent="1">'
                         f'<mxGeometry x="0" y="48" width="{self.W}" height="24" as="geometry"/></mxCell>')
        for k, b in self.boxes.items():
            fill, stroke = PALETTE[b["color"]]
            html = f"<b>{escape(b['title'])}</b><br><font style='font-size:11px'>{escape(b['sub']).replace(chr(10), '<br>')}</font>"
            cells.append(f'<mxCell id="{k}" value="{escape(html, {chr(34): "&quot;"})}" style="rounded=1;whiteSpace=wrap;html=1;'
                         f'arcSize=16;strokeWidth=2;shadow=1;fontFamily=Helvetica;fontSize=13;fontColor={INK};'
                         f'fillColor={fill};strokeColor={stroke};" vertex="1" parent="1">'
                         f'<mxGeometry x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" as="geometry"/></mxCell>')
            if b["badge"] is not None:
                cells.append(f'<mxCell id="{k}_badge" value="{b["badge"]}" style="ellipse;html=1;fontStyle=1;fontColor=#ffffff;'
                             f'fillColor={stroke};strokeColor=#ffffff;strokeWidth=2;fontSize=12;" vertex="1" parent="1">'
                             f'<mxGeometry x="{b["x"] - 9}" y="{b["y"] - 9}" width="26" height="26" as="geometry"/></mxCell>')
        for i, e in enumerate(self.edges):
            s, t = self.boxes[e["src"]], self.boxes[e["dst"]]
            (sx, sy), (tx, ty) = e["points"][0], e["points"][-1]
            ex, ey = (sx - s["x"]) / s["w"], (sy - s["y"]) / s["h"]
            nx, ny = (tx - t["x"]) / t["w"], (ty - t["y"]) / t["h"]
            dash = "dashed=1;" if e["dashed"] else ""
            label = escape(e["label"] or "")
            pts = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in e["points"][1:-1])
            cells.append(f'<mxCell id="e{i}" value="{label}" style="edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;'
                         f'endArrow=block;endFill=1;strokeWidth=2;strokeColor={e["color"]};fontColor={e["color"]};'
                         f'fontStyle=2;fontSize=11;labelBackgroundColor=#ffffff;{dash}'
                         f'exitX={ex:.3f};exitY={ey:.3f};exitDx=0;exitDy=0;entryX={nx:.3f};entryY={ny:.3f};entryDx=0;entryDy=0;" '
                         f'edge="1" parent="1" source="{e["src"]}" target="{e["dst"]}">'
                         f'<mxGeometry relative="1" as="geometry"><Array as="points">{pts}</Array></mxGeometry></mxCell>')
        for j, (text, color) in enumerate(self.legend):
            fill, stroke = PALETTE[color]
            x = 40 + j * 215
            cells.append(f'<mxCell id="lg{j}" value="{escape(text)}" style="rounded=1;html=1;fontSize=11;fillColor={fill};'
                         f'strokeColor={stroke};fontColor={INK};" vertex="1" parent="1">'
                         f'<mxGeometry x="{x}" y="{self.H - 36}" width="195" height="24" as="geometry"/></mxCell>')
        xml = (f'<mxfile host="app.diagrams.net"><diagram id="{self.name}" name="{escape(self.title)}">'
               f'<mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" guides="1" arrows="1" connect="1" page="1" '
               f'pageScale="1" pageWidth="{self.W}" pageHeight="{self.H}" math="0" shadow="0"><root>'
               + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
        path.write_text(xml, encoding="utf8")


def pipeline_diagram():
    d = Diagram("pipeline", 1120, 510, "Fixora Integer Only Training Loop",
                "every operation inside the loop runs on integers")
    w, h = 170, 84
    xs = [30, 250, 470, 690, 910]
    top, bot = 95, 300
    d.box("sensor", xs[0], top, w, h, "Sensor Codes", "8 bit inputs\nrange 0 to 127", "yellow")
    d.box("fwd", xs[1], top, w, h, "Integer Forward", "int8 weights\nint32 accumulators", "blue")
    d.box("blk", xs[2], top, w, h, "Block Shift", "hidden layer\nrequantized to 7 bits", "blue")
    d.box("smx", xs[3], top, w, h, "Base Two Softmax", "256 entry\nlookup table", "blue")
    d.box("bwd", xs[4], top, w, h, "Integer Backprop", "error terms\nin Q15 format", "blue")
    d.box("sr", xs[4], bot, w, h, "Stochastic Shift", "xorshift32\nrounding noise", "green")
    d.box("upd", xs[3], bot, w, h, "Weight Update", "int8 weights\nclamped to 127", "green")
    d.box("occ", xs[1], bot, w, h, "Occupancy Monitor", "nonzero updates\nper mille", "orange")
    d.box("ogsc", xs[0], bot, w, h, "OGSC Controller", "per layer\nshift offset", "orange")
    cy, by = top + h / 2, bot + h / 2
    for a, b, i in [("sensor", "fwd", 0), ("fwd", "blk", 1), ("blk", "smx", 2), ("smx", "bwd", 3)]:
        d.edge(a, b, [(xs[i] + w, cy), (xs[i + 1], cy)], color=PALETTE["blue"][1])
    d.edge("bwd", "sr", [(xs[4] + w / 2, top + h), (xs[4] + w / 2, bot)], "gradient",
           (xs[4] + w / 2, (top + h + bot) / 2), PALETTE["green"][1])
    d.edge("sr", "upd", [(xs[4], by), (xs[3] + w, by)], color=PALETTE["green"][1])
    mid = (top + h + bot) / 2
    d.edge("upd", "fwd", [(xs[3] + 50, bot), (xs[3] + 50, mid), (xs[1] + w / 2, mid), (xs[1] + w / 2, top + h)],
           "next sample", ((xs[1] + w / 2 + xs[3] + 50) / 2, mid), PALETTE["blue"][1])
    d.edge("upd", "occ", [(xs[3], by), (xs[1] + w, by)], "update counts", ((xs[1] + w + xs[3]) / 2, by), PALETTE["orange"][1])
    d.edge("occ", "ogsc", [(xs[1], by), (xs[0] + w, by)], color=PALETTE["orange"][1])
    low = bot + h + 48
    d.edge("ogsc", "sr", [(xs[0] + w / 2, bot + h), (xs[0] + w / 2, low), (xs[4] + w / 2, low), (xs[4] + w / 2, bot + h)],
           "new shift sent back every 256 samples", ((xs[0] + xs[4] + w) / 2, low), PALETTE["orange"][1], dashed=True)
    d.legend = [("Input", "yellow"), ("Forward and backward path", "blue"), ("Weight update", "green"), ("OGSC feedback", "orange")]
    return d


def workflow_diagram():
    d = Diagram("workflow", 1140, 520, "How Fixora Works From Data to Results",
                "data source: UCI Machine Learning Repository, loaded through scikit-learn")
    w, h = 180, 96
    xs = [40, 260, 480, 700, 920]
    r1, r2 = 115, 335
    steps_top = [
        ("data", "Public Datasets", "Digits, Breast Cancer\nand Wine from UCI", "yellow"),
        ("export", "Export Data", "scale features to 0 to 127\nsave as 8 bit CSV files", "yellow"),
        ("build", "Compile Trainer", "g++ builds the\nC++ source code", "purple"),
        ("split", "Split Data", "stratified 80 by 20 split\nfive fixed random seeds", "purple"),
        ("train", "Integer Training", "30 epochs, one sample\nat a time with OGSC", "blue"),
    ]
    steps_bot = [
        ("test", "Test Model", "count misclassified\ntest samples", "blue"),
        ("sweep", "Run Sweep", "repeat steps 4 to 6\nfor all 180 settings", "green"),
        ("save", "Save Raw Results", "sweep and training\ncurve CSV files", "green"),
        ("tables", "Build Tables", "errors, accuracy grid\nand model memory", "red"),
        ("figures", "Draw Figures", "pipeline diagram\nand result plots", "red"),
    ]
    for i, (k, t, s, c) in enumerate(steps_top):
        d.box(k, xs[i], r1, w, h, t, s, c, badge=i + 1)
    for i, (k, t, s, c) in enumerate(steps_bot):
        d.box(k, xs[4 - i], r2, w, h, t, s, c, badge=i + 6)
    keys_top = [k for k, *_ in steps_top]
    keys_bot = [k for k, *_ in steps_bot]
    for i in range(4):
        d.edge(keys_top[i], keys_top[i + 1], [(xs[i] + w, r1 + h / 2), (xs[i + 1], r1 + h / 2)])
        d.edge(keys_bot[i], keys_bot[i + 1], [(xs[4 - i], r2 + h / 2), (xs[3 - i] + w, r2 + h / 2)])
    d.edge("train", "test", [(xs[4] + w / 2, r1 + h), (xs[4] + w / 2, r2)])
    d.legend = [("Data", "yellow"), ("Build and split", "purple"), ("Training and testing", "blue"),
                ("Experiments", "green"), ("Outputs", "red")]
    return d


def results():
    raw = pd.read_csv(TABLES / "sweep_raw.csv")
    cv = pd.read_csv(TABLES / "curves_digits_L11.csv")
    grid = raw[raw.dataset == "digits"].pivot(index="L", columns="method", values="accuracy")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.05))

    for m in ["float", "rtn", "sr", "fixora"]:
        lab, c, mk = STYLE[m]
        axs[0].plot(grid.index, grid[m], marker=mk, ms=3.2, lw=1.2, color=c, label=lab)
    axs[0].set_xlabel("Learning rate shift L (rate is $2^{-L}$)")
    axs[0].set_ylabel("Test accuracy (%)")
    axs[0].set_title("(a) Sensitivity on Digits", fontsize=8)
    axs[0].set_xticks(range(1, 13))
    axs[0].legend(fontsize=6.2, loc="lower right", bbox_to_anchor=(1.03, 0.13), frameon=False)

    for m in ["float", "rtn", "sr", "fixora"]:
        lab, c, _ = STYLE[m]
        d = cv[cv.method == m]
        axs[1].plot(d.epoch, 100 * d.correct // 355, color=c, lw=1.3, label=lab)
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Test accuracy (%)")
    axs[1].set_title("(b) Training at L equal to 11", fontsize=8)

    for m in ["rtn", "sr", "fixora"]:
        lab, c, _ = STYLE[m]
        d = cv[cv.method == m]
        axs[2].plot(d.epoch, d.occupancy_permille, color=c, lw=1.3, label=lab)
    axs[2].axhline(10, color="#777", lw=0.8, ls=":")
    axs[2].text(30, 10.8, "underflow floor", ha="right", fontsize=6, color="#555")
    axs[2].set_xlabel("Epoch")
    axs[2].set_ylabel("Update occupancy (per mille)")
    axs[2].set_title("(c) Occupancy at L equal to 11", fontsize=8)
    axs[2].set_yticks(range(0, 31, 5))
    axs[2].set_ylim(-1, 30)
    axs[2].legend(fontsize=6.2, loc="upper left", frameon=False)

    for a in axs[:2]:
        a.set_yticks(range(0, 101, 20))
        a.set_ylim(0, 102)
    for a in axs[1:]:
        a.set_xticks([1, 10, 20, 30])
    for a in axs:
        a.grid(alpha=0.25, lw=0.5)
        a.tick_params(labelsize=7)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(FIGURES / "fig2_fixora_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    p = pipeline_diagram()
    p.render(FIGURES / "fig1_fixora_pipeline.png")
    p.drawio(DOCS / "fixora_pipeline.drawio")
    w = workflow_diagram()
    w.render(FIGURES / "fig0_fixora_workflow.png")
    w.drawio(DOCS / "fixora_workflow.drawio")
    results()


if __name__ == "__main__":
    main()
