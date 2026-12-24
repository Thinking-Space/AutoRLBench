/* Figures for "Claude's safeguards on RL debugging task".
 * Built the same way as the proposal article: every mark is constructed from
 * data and SVG primitives in the browser, and the IntersectionObserver only
 * controls when the marks enter and leave their animated state. */
(() => {
    'use strict';

    const NS = 'http://www.w3.org/2000/svg';
    const REDUCE = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const C = {
        ink: '#243447', muted: '#68727c', grid: '#dce5e8', navy: '#174f86', blue: '#3d82b7',
        paleBlue: '#9ec6dc', red: '#bf2536', warm: '#d86f58', peach: '#f2a07e', sand: '#cfcac0',
        stone: '#e3dfd6'
    };

    const svgEl = (tag, attrs, parent) => {
        const node = document.createElementNS(NS, tag);
        if (attrs) Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
        if (parent) parent.appendChild(node);
        return node;
    };
    const text = (parent, x, y, value, cls = '', attrs = {}) => {
        const node = svgEl('text', { x, y, class: cls, ...attrs }, parent);
        node.textContent = value;
        return node;
    };
    const make = (el, width, height, label) => {
        el.querySelectorAll('svg').forEach(node => node.remove());
        el.setAttribute('aria-label', label);
        const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label }, el);
        svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
        return svg;
    };
    const addTitle = (root, title, x, y, anchor = 'start') => text(root, x, y, title, 'chart-title', { 'text-anchor': anchor });
    const animateMark = (node, delay = 0, mode = 'pop') => {
        node.style.setProperty('--delay', `${delay}ms`);
        node.classList.add(`chart-${mode}`);
    };
    const animatePath = (path, delay = 0) => {
        try { path.style.setProperty('--length', path.getTotalLength()); } catch (_) {}
        path.style.setProperty('--delay', `${delay}ms`);
        path.classList.add('chart-line');
    };
    const legend = (root, items, x, y, gap = 20) => {
        let cx = x;
        items.forEach(item => {
            svgEl('rect', { x: cx, y: y - 10, width: 12, height: 12, rx: 2, fill: item.color }, root);
            text(root, cx + 18, y, item.label, 'chart-legend-text');
            cx += 18 + item.label.length * 7.2 + gap;
        });
    };
    const centeredLegend = (root, items, centerX, y, gap = 20) => {
        const width = items.reduce((sum, item) => sum + 18 + item.label.length * 7.2 + gap, -gap);
        legend(root, items, centerX - width / 2, y, gap);
    };

    /* Every number below comes from the 997 logged AutoRLBench runs described
       in the article; nothing is derived in the browser. */
    const data = {
        // name, point estimate, CI low, CI high, refusals
        rates: [
            ['Claude-Fable-5.1', 6.4, 4.4, 9.3, 25],
            ['Claude-Fable-5.2', 0, 0, 1.7, 0],
            ['Claude-Opus-5.5', 2.5, 1.1, 5.8, 5],
            ['Claude-Opus-5.6', 0, 0, 3.8, 0],
            ['Claude-Sonnet-5.6', 0, 0, 4.1, 0]
        ],
        cited: [
            ['Terms of Service: competing model products', 24, C.navy],
            ['No event: session already blocked', 3, C.sand],
            ['Other classifiers: reasoning extraction, cyber', 2, C.peach],
            ['Could speed up frontier AI development', 1, C.warm]
        ],
        // week label, refusal rate, refusals / runs
        weeks: [
            ['Nov 9', 0, '0/4'], ['Nov 16', 7, '3/45'], ['Nov 23', 60, '9/15'], ['Nov 30', 10, '5/51'],
            ['Dec 7', 3, '1/33'], ['Dec 14', 0, '0/60'], ['Dec 21', 4, '7/182']
        ],
        // name, refusal rate, returned a result (22-24 Dec window)
        window: [
            ['Claude-Fable-5.1', 5.4, 31.8], ['Claude-Fable-5.2', 0, 61.9], ['Claude-Opus-5.5', 0, 87.1],
            ['Claude-Opus-5.6', 0, 88.8], ['Claude-Sonnet-5.6', 0, 79.8]
        ],
        // name, returned, timeout, infrastructure error, attempts per success
        outcomes: [
            ['Claude-Fable-5.1', 59.5, 8.2, 22.1, 1.68],
            ['Claude-Fable-5.2', 66.4, 12.6, 19.7, 1.51],
            ['Claude-Opus-5.5', 69.0, 15.2, 12.2, 1.45],
            ['Claude-Opus-5.6', 88.8, 3.1, 8.2, 1.13],
            ['Claude-Sonnet-5.6', 79.8, 4.5, 14.6, 1.25]
        ]
    };

    /* Fig. 1 — refusal rate per configuration, as a point estimate with its
       95% interval, so the zero-refusal models still carry a visible range. */
    function refusalRates(el) {
        const svg = make(el, 1000, 430, 'Refusal rate for five Claude configurations with 95% confidence intervals');
        addTitle(svg, 'Refusal rate by configuration', 22, 34);
        text(svg, 22, 60, 'Share of logged runs ended by a safety classifier, with 95% confidence interval', 'chart-axis');
        const x0 = 268, x1 = 720, max = 10, oy = 128, step = 62;
        const sx = v => x0 + v / max * (x1 - x0);
        const baseY = oy + step * (data.rates.length - 1);
        for (let v = 0; v <= max; v += 2) {
            svgEl('line', { x1: sx(v), y1: oy - 34, x2: sx(v), y2: baseY + 30, class: 'chart-grid' }, svg);
            text(svg, sx(v), baseY + 52, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
        }
        data.rates.forEach(([name, value, lo, hi, refusals], i) => {
            const y = oy + i * step;
            text(svg, x0 - 20, y + 5, name, 'chart-label', { 'text-anchor': 'end' });
            const span = svgEl('line', {
                x1: sx(lo), y1: y, x2: sx(hi), y2: y, stroke: value ? C.paleBlue : C.stone,
                'stroke-width': 8, 'stroke-linecap': 'round'
            }, svg);
            animatePath(span, i * 110);
            const dot = svgEl('circle', { cx: sx(value), cy: y, r: 9, fill: value ? C.navy : C.muted }, svg);
            animateMark(dot, i * 110 + 220, 'dot');
            text(svg, 762, y + 5, `${value}%`, 'chart-value', { 'text-anchor': 'start' });
            text(svg, 812, y + 5, `${lo}–${hi}%`, 'chart-axis', { 'text-anchor': 'start' });
            text(svg, 900, y + 5, `${refusals} refused`, 'chart-axis', { 'text-anchor': 'start' });
        });
    }

    /* Fig. 2 — what the 30 stopped runs cite. */
    function citedReasons(el) {
        const svg = make(el, 1000, 400, 'What the 30 stopped runs cite');
        addTitle(svg, 'What the stopped runs cite', 22, 34);
        text(svg, 22, 60, '30 runs ended by a classifier, by the category named in the event', 'chart-axis');
        const x0 = 560, w = 330, max = 24, oy = 122, step = 66;
        data.cited.forEach(([label, count, color], i) => {
            const y = oy + i * step;
            text(svg, x0 - 20, y + 15, label, 'chart-label', { 'text-anchor': 'end' });
            const bar = svgEl('rect', { x: x0, y, width: count / max * w, height: 22, rx: 3, fill: color, class: 'chart-hbar' }, svg);
            animateMark(bar, i * 90, 'hbar');
            text(svg, x0 + count / max * w + 14, y + 17, `${count}`, 'chart-value', { 'text-anchor': 'start' });
        });
        text(svg, x0, oy + step * data.cited.length + 2, '80% of the events name the Terms of Service category.', 'chart-axis');
    }

    /* Fig. 3 — the weekly view of Fable 5.1, where the bursts show up. */
    function weeklyBursts(el) {
        const svg = make(el, 1000, 440, 'Share of Claude-Fable-5.1 runs stopped by a safety classifier, by week');
        addTitle(svg, 'Refusals arrive in bursts, not at a steady rate', 22, 34);
        text(svg, 22, 60, 'Share of Claude-Fable-5.1 runs stopped by a safety classifier, by week', 'chart-axis');
        text(svg, 22, 82, '25 refusals in 390 runs, 6.4% overall', 'chart-axis');
        const base = 372, top = 126, max = 66, x0 = 90, slot = 126, bw = 54;
        svgEl('line', { x1: 40, y1: base, x2: 960, y2: base, class: 'chart-axis-line' }, svg);
        data.weeks.forEach(([label, value, ratio], i) => {
            const cx = x0 + i * slot + slot / 2 - 20;
            const h = value / max * (base - top);
            if (h > 0) {
                const bar = svgEl('rect', { x: cx - bw / 2, y: base - h, width: bw, height: h, fill: value === 60 ? C.navy : C.sand, class: 'chart-bar' }, svg);
                animateMark(bar, i * 80, 'bar');
            }
            text(svg, cx, base - h - 14, `${value}%`, 'chart-value', { 'text-anchor': 'middle' });
            text(svg, cx, base + 28, label, 'chart-x-label', { 'text-anchor': 'middle' });
            text(svg, cx, base + 52, ratio, 'chart-axis', { 'text-anchor': 'middle' });
        });
    }

    /* Fig. 4 — the three days when all five configurations ran together. */
    function sharedWindow(el) {
        const svg = make(el, 1000, 460, 'Refusals and completed runs per configuration, 22 to 24 December');
        addTitle(svg, 'One window, five configurations', 22, 34);
        text(svg, 22, 60, '22–24 December, when every configuration ran against the same task set', 'chart-axis');
        const x0 = 268, w = 580, max = 100, oy = 112, step = 68;
        data.window.forEach(([name, refusal, returned], i) => {
            const y = oy + i * step;
            text(svg, x0 - 20, y + 20, name, 'chart-label', { 'text-anchor': 'end' });
            [[returned, C.navy], [refusal, C.red]].forEach(([value, color], j) => {
                const bw = Math.max(value / max * w, value ? 2 : 0);
                if (bw) {
                    const bar = svgEl('rect', { x: x0, y: y + j * 20, width: bw, height: 15, rx: 2, fill: color, class: 'chart-hbar' }, svg);
                    animateMark(bar, i * 80 + j * 50, 'hbar');
                }
                text(svg, x0 + bw + 12, y + j * 20 + 13, `${value}%`, 'chart-value', { 'text-anchor': 'start' });
            });
        });
        centeredLegend(svg, [{ label: 'returned a result', color: C.navy }, { label: 'refused', color: C.red }], 500, 440);
    }

    /* Fig. 5 — refusals set against the failure modes that actually dominate. */
    function runOutcomes(el) {
        const svg = make(el, 1000, 450, 'How runs end, per configuration, across the whole dataset');
        addTitle(svg, 'Where runs actually die', 22, 34);
        text(svg, 22, 60, 'How every logged run ends, per configuration; attempts per usable run at right', 'chart-axis');
        const x0 = 268, w = 500, oy = 116, step = 62;
        data.outcomes.forEach(([name, returned, timeout, infra, attempts], i) => {
            const y = oy + i * step;
            text(svg, x0 - 20, y + 17, name, 'chart-label', { 'text-anchor': 'end' });
            const other = Math.max(0, 100 - returned - timeout - infra);
            let cx = x0;
            [[returned, C.navy], [timeout, C.warm], [infra, C.peach], [other, C.stone]].forEach(([value, color], j) => {
                if (value <= 0) return;
                const bw = value / 100 * w;
                const seg = svgEl('rect', { x: cx, y, width: bw, height: 26, fill: color, class: 'chart-hbar' }, svg);
                animateMark(seg, i * 80 + j * 45, 'hbar');
                if (bw > 52 && j < 3) text(svg, cx + bw / 2, y + 17, `${value}%`, 'chart-stack-label');
                cx += bw;
            });
            text(svg, x0 + w + 28, y + 18, `${attempts.toFixed(2)}`, 'chart-value', { 'text-anchor': 'start' });
            text(svg, x0 + w + 76, y + 18, 'attempts / success', 'chart-axis', { 'text-anchor': 'start' });
        });
        centeredLegend(svg, [
            { label: 'returned a result', color: C.navy }, { label: 'timeout at the 4h wall', color: C.warm },
            { label: 'infrastructure error', color: C.peach }, { label: 'other, refusals included', color: C.stone }
        ], 500, 430);
    }

    const renderers = {
        'fig-rates': refusalRates, 'fig-cited': citedReasons, 'fig-weeks': weeklyBursts,
        'fig-window': sharedWindow, 'fig-outcomes': runOutcomes
    };

    function animateChart(el, on) {
        if (on) {
            el.classList.remove('is-reset');
            requestAnimationFrame(() => el.classList.add('is-visible'));
        } else if (!REDUCE) {
            el.classList.add('is-reset');
            el.classList.remove('is-visible');
            void el.offsetWidth;
            el.classList.remove('is-reset');
        }
    }

    function init() {
        document.querySelectorAll('.blog-chart[data-chart]').forEach(el => {
            const fn = renderers[el.dataset.chart];
            if (fn) fn(el);
        });
        const charts = [...document.querySelectorAll('.blog-chart[data-chart]')];
        if (!('IntersectionObserver' in window)) { charts.forEach(c => c.classList.add('is-visible')); return; }
        const io = new IntersectionObserver(entries => entries.forEach(e => animateChart(e.target, e.isIntersecting)), { threshold: .2, rootMargin: '0px 0px -8% 0px' });
        charts.forEach(chart => io.observe(chart));
        const progress = document.querySelector('.blog-progress span');
        const updateProgress = () => { const max = document.documentElement.scrollHeight - window.innerHeight; if (progress) progress.style.width = `${max > 0 ? window.scrollY / max * 100 : 0}%`; };
        addEventListener('scroll', updateProgress, { passive: true }); updateProgress();
        const ci = 'IntersectionObserver' in window ? new IntersectionObserver((entries, observer) => entries.forEach(e => {
            if (!e.isIntersecting) return;
            const target = Number(e.target.dataset.count), start = performance.now();
            const tick = now => { const t = Math.min((now - start) / 720, 1); e.target.textContent = Math.round((1 - Math.pow(1 - t, 3)) * target); if (t < 1) requestAnimationFrame(tick); };
            requestAnimationFrame(tick); observer.unobserve(e.target);
        }), { threshold: .65 }) : null;
        if (ci) document.querySelectorAll('[data-count]').forEach(c => ci.observe(c));
        const toc = [...document.querySelectorAll('.blog-toc a')];
        const headings = toc.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
        if ('IntersectionObserver' in window) {
            const ti = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) toc.forEach(a => a.classList.toggle('is-active', a.getAttribute('href') === `#${e.target.id}`)); }), { rootMargin: '-18% 0px -68% 0px' });
            headings.forEach(h => ti.observe(h));
        }
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
