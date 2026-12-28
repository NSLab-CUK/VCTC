"""Draw the proposal's Figure 2 workflow as an English vector figure.

The source proposal describes Figure 2 in its planned-figures table and has no
embedded artwork. This diagram follows proposal Sections 5--6 and the executed
single-cutoff VCTC algorithm. Run from any directory with the bundled Python.
"""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
sys.path.insert(0, str(ROOT / '_deps'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw_workflow():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.3,
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
        'svg.fonttype': 'none',
    })
    fig, ax = plt.subplots(figsize=(16.4 / 2.54, 14.5 / 2.54))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 16.4), ylim=(-0.1, 14.4))
    ax.set_aspect('equal')
    ax.axis('off')
    ink = '#253342'
    blue = '#32658A'
    teal = '#367B72'
    boxes = []

    def box(x, y, width, height, title, lines, color=blue, fill='#F3F7FA', size=8.1, spacing=1.2):
        patch = FancyBboxPatch((x, y), width, height,
            boxstyle='round,pad=0.025,rounding_size=0.10',
            edgecolor=color, facecolor=fill, linewidth=0.85)
        ax.add_patch(patch)
        title_text = ax.text(x + width / 2, y + height - 0.26, title,
            ha='center', va='center', fontsize=8.5, fontweight='bold', color=ink)
        body_text = ax.text(x + width / 2, y + (height - 0.40) / 2, '\n'.join(lines),
            ha='center', va='center', fontsize=size, color=ink, linespacing=spacing)
        boxes.append((patch, title_text, body_text))

    def arrow(start, end, color=ink, dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
            mutation_scale=9, linewidth=0.85, color=color,
            linestyle=(0, (3, 2)) if dashed else '-', shrinkA=2, shrinkB=2))

    def route(points, color=ink, dashed=False):
        ax.plot(*zip(*points[:-1]), color=color, linewidth=0.85,
            linestyle=(0, (3, 2)) if dashed else '-', solid_capstyle='round')
        arrow(points[-2], points[-1], color=color, dashed=dashed)

    box(0.4, 12.75, 15.2, 1.1, 'Freeze information at prediction cutoff $T$', [
        r'Directed events with $t<T$; known nodes $V_T$; ordered candidates $u\ne v$'])

    box(0.4, 10.8, 9.3, 1.2, r'Structural history $[T-W,T)$', [
        'Incoming and outgoing event lists and partner counts',
        r'Compute both candidate orientations $(u,v)$ and $(v,u)$'])
    box(10.3, 10.55, 5.3, 1.45, r'Complete history $t<T$', [
        r'$h_{uv}=1$ if $u\to v$ occurred before $T$',
        r'$h_{uv}=0$ otherwise'], color=teal, fill='#F2F8F6', size=7.8)
    arrow((5.05, 12.75), (5.05, 12))
    arrow((12.95, 12.75), (12.95, 12))

    box(0.4, 8.25, 4.4, 1.8, 'Observed closure', [
        r'Strict paths $u\to w\to v$',
        r'$0<t_j-s_i\leq\delta$',
        r'$C_{uvw}=x^{\mathsf{T}}Ky$'])
    box(5.1, 8.25, 4.6, 1.8, 'Fixed-count reference', [
        'Fix times and partner counts',
        r'Exact $\mu_{uvw}$ and $V_{uvw}$',
        r'from $S,\,R_2,\,C_2,\,F$'], size=7.8)
    route([(5.05, 10.8), (5.05, 10.45), (2.6, 10.45), (2.6, 10.05)])
    route([(5.05, 10.45), (7.4, 10.45), (7.4, 10.05)])

    box(0.4, 5.75, 9.3, 1.75, 'Aggregate over mediators', [
        r'$D_{uv}=\sum_w(C_{uvw}-\mu_{uvw})$',
        r'$V_{uv}=\sum_w V_{uvw}\qquad Q_{uv}=\sum_w n_{uw}n_{wv}$'], spacing=1.5)
    route([(2.6, 8.25), (2.6, 7.9), (5.05, 7.9), (5.05, 7.5)])
    route([(7.4, 8.25), (7.4, 7.9), (5.05, 7.9)])

    box(10.3, 5.95, 5.3, 3.25, 'Base features', [
        'Windowed support and activity',
        r'CN, RA, $\log(1+Q)$',
        'Endpoint in- and out-activity',
        'Full-history direction and memory',
        'Frequency, recency, reverse edge'], color=teal, fill='#F2F8F6', size=7.8)
    arrow((12.95, 10.55), (12.95, 9.2), color=teal)
    route([(9.7, 11.4), (10.0, 11.4), (10.0, 7.7), (10.3, 7.7)], color=teal)

    box(0.4, 3.9, 9.3, 1.4, 'Variance calibration and support shrinkage', [
        r'$Z_{uv}=\dfrac{Q_{uv}}{Q_{uv}+\kappa}\,'
        r'\dfrac{D_{uv}}{\sqrt{V_{uv}+\varepsilon}}$'], size=10)
    arrow((5.05, 5.75), (5.05, 5.3))

    box(0.4, 1.95, 15.2, 1.15, 'Construct candidate features and select the history-state readout', [
        r'$\boldsymbol{\phi}_{uv}=[\mathrm{base},\,Z_{uv},\,Z_{vu}]$'
        r'    with signed closure scores in both directions'])
    arrow((5.05, 3.9), (5.05, 3.1))
    arrow((12.95, 5.95), (12.95, 3.1), color=teal)
    route([(15.6, 11.3), (16.0, 11.3), (16.0, 2.53), (15.6, 2.53)], color=teal, dashed=True)

    box(0.4, 0.05, 7.3, 1.2, r'First links $\;h_{uv}=0$', [
        r'$\widehat p_{uv}(T,H)=\sigma(b_0+\boldsymbol{\beta}_0^{\mathsf{T}}\boldsymbol{\phi}_{uv})$'], size=8.2)
    box(8.3, 0.05, 7.3, 1.2, r'Repeated interactions $\;h_{uv}=1$', [
        r'$\widehat p_{uv}(T,H)=\sigma(b_1+\boldsymbol{\beta}_1^{\mathsf{T}}\boldsymbol{\phi}_{uv})$'], size=8.2)
    route([(8.0, 1.95), (8.0, 1.6), (4.05, 1.6), (4.05, 1.25)])
    route([(8.0, 1.6), (11.95, 1.6), (11.95, 1.25)])

    # Detect text escaping its intended box before exporting the vector figure.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, title_text, body_text in boxes:
        boundary = patch.get_window_extent(renderer)
        for artist in (title_text, body_text):
            extent = artist.get_window_extent(renderer)
            if (extent.x0 < boundary.x0 or extent.x1 > boundary.x1 or
                    extent.y0 < boundary.y0 or extent.y1 > boundary.y1):
                raise RuntimeError(f'Text exceeds workflow box: {artist.get_text()}')
        if title_text.get_window_extent(renderer).overlaps(body_text.get_window_extent(renderer)):
            raise RuntimeError(f'Title and body overlap: {title_text.get_text()}')

    output = ROOT.parent / 'paper' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(output / f'vctc_workflow.{suffix}', dpi=240, facecolor='white')
    plt.close(fig)
    print(output / 'vctc_workflow.pdf')


if __name__ == '__main__':
    draw_workflow()
