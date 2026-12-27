/* Figures for "Where Claude Loses Ground on RL Debugging".
 * Matches the AutoRLBench editorial chart system (blog-initial-release-charts.js):
 * every mark is constructed from verified trajectory data and SVG primitives,
 * with interactive tabs, tooltips, and viewport-triggered transitions. */
(() => {
    'use strict';

    const NS = 'http://www.w3.org/2000/svg';
    const REDUCE = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const C = {
        ink: '#243447', muted: '#68727c', grid: '#dce5e8', navy: '#174f86', blue: '#3d82b7',
        paleBlue: '#9ec6dc', red: '#bf2536', warm: '#d86f58', peach: '#f2a07e', sand: '#cfcac0',
        stone: '#e8e4dc', white: '#fbfaf8', claude: '#BA5B3C', gpt: '#1b1d20', gemini: '#1771E8'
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
            cx += 18 + item.label.length * 7.1 + gap;
        });
    };
    const centeredLegend = (root, items, centerX, y, gap = 20) => {
        const width = items.reduce((sum, item) => sum + 18 + item.label.length * 7.1 + gap, -gap);
        legend(root, items, centerX - width / 2, y, gap);
    };

    const makeTooltip = (container) => {
        let tip = container.querySelector('.chart-bar-tip');
        if (!tip) {
            tip = document.createElement('div');
            tip.className = 'chart-bar-tip';
            container.appendChild(tip);
        }
        return {
            show(evt, title, lines) {
                tip.innerHTML = `<strong>${title}</strong>${lines.map(l => `<span>${l}</span>`).join('')}`;
                const rect = container.getBoundingClientRect();
                const left = Math.min(Math.max(12, evt.clientX - rect.left + 12), Math.max(12, rect.width - 240));
                const top = Math.max(10, evt.clientY - rect.top - 54);
                tip.style.left = `${left}px`;
                tip.style.top = `${top}px`;
                tip.classList.add('is-open');
            },
            hide() { tip.classList.remove('is-open'); }
        };
    };

    const buildTabs = (el, tabs, activeKey, metaText, onSelect) => {
        el.querySelectorAll('.release-chart-tabs').forEach(n => n.remove());
        const bar = document.createElement('div');
        bar.className = 'release-chart-tabs';
        const grp = document.createElement('div');
        grp.className = 'release-tab-group';
        tabs.forEach(t => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `release-tab${t.key === activeKey ? ' is-active' : ''}`;
            btn.textContent = t.label;
            btn.setAttribute('aria-pressed', String(t.key === activeKey));
            btn.addEventListener('click', () => { btn.parentNode.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', 'false')); btn.setAttribute('aria-pressed', 'true'); onSelect(t.key); });
            grp.appendChild(btn);
        });
        bar.appendChild(grp);
        if (metaText) {
            const meta = document.createElement('span');
            meta.className = 'release-tab-meta';
            meta.textContent = metaText;
            bar.appendChild(meta);
        }
        el.prepend(bar);
    };

    /* Verified dataset computed from the 26 Dec 2026 AutoRLBench evaluation snapshot:
       1,542 logged Claude sessions, counting retries separately. */
    const DATA = {
        // Fig 1: name, refusal%, ciLo, ciHi, refused, total, issuePass%, solPass%, isLegacy
        // Scores use each model's first evaluation round. Fable 5.1 remains a historical reference.
        refusals: [
            ['Claude-Fable-5.1', 5.9, 4.1, 8.4, 26, 444, 6.2, 7.1, true],
            ['Claude-Fable-5.2', 0.3, 0.0, 1.5, 1, 363, 15.4, 10.0, false],
            ['Claude-Opus-5.5', 28.3, 24.3, 32.7, 125, 442, 11.5, 15.0, false],
            ['Claude-Opus-5.6', 0.7, 0.1, 3.8, 1, 147, 6.5, 16.7, false],
            ['Claude-Sonnet-5.6', 2.7, 1.1, 6.8, 4, 146, 6.5, 12.5, false]
        ],
        // Fig 2a: Matched 34 Issue tasks — name, family, medThinkK, pass%, tiered, medMin, thkPerPassM (full-corpus)
        matchedCompute: [
            ['GPT-6.2-Astra', 'gpt', 9.3, 32.4, 0.32, 6.7, 0.03],
            ['Claude-Fable-5.2', 'claude', 505.8, 11.8, 0.12, 94.1, 5.1],
            ['Claude-Opus-5.5', 'claude', 675.7, 11.8, 0.13, 99.3, 6.6],
            ['Claude-Opus-5.6', 'claude', 725.2, 14.7, 0.14, 110.4, 5.0],
            ['Claude-Sonnet-5.6', 'claude', 765.7, 14.7, 0.13, 104.1, 5.8]
        ],
        // Fig 2b: Per-turn bloat (clean Issue, Dec 25) — model, meanPctIn10k, meanTrivPct, medTrivGe10k, medApiPct
        bloat: [
            ['Claude-Fable-5.2', 74.0, 51.0, 0.0, 99.3],
            ['Claude-Opus-5.5', 68.0, 53.3, 0.0, 99.2],
            ['Claude-Opus-5.6', 76.6, 49.4, 0.0, 98.5],
            ['Claude-Sonnet-5.6', 80.7, 49.8, 0.0, 98.4]
        ],
        // Fig 3: Opus/Sonnet 5.6 token quartiles — range, precision, recall, tiered score, median minutes
        quartiles: [
            ['Lowest quarter', 0.789, 0.493, 0.00, 0.28, 60],
            ['Q2', 0.755, 0.453, 0.00, 0.27, 84],
            ['Q3', 0.603, 0.422, 0.00, 0.25, 121],
            ['Highest quarter', 0.350, 0.225, 0.00, 0.20, 171]
        ],
        // Fig 4: Diagnosis milestones on 34 matched Issue tasks — model, family, named%, allComponents%, allDefects%
        cognitive: [
            ['GPT-6.2-Astra', 'gpt', 85.3, 44.1, 35.3, '15/34', '12/34'],
            ['Claude-Opus-5.6', 'claude', 73.5, 26.5, 17.6, '9/34', '6/34'],
            ['Claude-Sonnet-5.6', 'claude', 76.5, 26.5, 17.6, '9/34', '6/34']
        ],
        // Fig 5: Solution paralysis (Dec 25) — model, family, firstEditMin, firstEditPct, pass%, timeout%, cleanFail%, neverEdit%
        paralysis: [
            ['GPT-6.2-Astra', 'gpt', 9.7, 65.6, 41.2, 0.0, 58.8, 0.0],
            ['Claude-Fable-5.2', 'claude', 56.5, 69.0, 35.3, 0.0, 64.7, 0.0],
            ['Claude-Opus-5.5', 'claude', 60.7, 81.7, 17.6, 0.0, 82.4, 0.0],
            ['Claude-Opus-5.6', 'claude', 79.7, 85.0, 23.5, 0.0, 76.5, 0.0],
            ['Claude-Sonnet-5.6', 'claude', 60.3, 82.9, 29.4, 0.0, 70.6, 0.0]
        ],
        // Fig 6a: Category pass rates on the 34-task comparison
        categories: [
            ['Infrastructure', 0.111, 0.444, 11.1, 44.4, 9, 9],
            ['Algorithm', 0.125, 0.188, 12.5, 18.8, 16, 16],
            ['Environment', 0.333, 0.667, 33.3, 66.7, 3, 3],
            ['Reward', 1.000, 0.667, 100.0, 66.7, 3, 3],
            ['Data', 0.000, 0.000, 0.0, 0.0, 2, 2],
            ['Configuration', 0.000, 0.000, 0.0, 0.0, 1, 1]
        ],
        // Fig 6b: Earlier-refusal (12 tasks) vs other tasks
        refusalShift: [
            ['GPT-6.2-Astra', 'gpt', 0.25, 0.25, 25.0, 25.0],
            ['Claude-Opus-5.5', 'claude', 0.167, 0.157, 16.7, 15.7],
            ['Claude-Opus-5.6', 'claude', 0.083, 0.137, 8.3, 13.7],
            ['Claude-Sonnet-5.6', 'claude', 0.083, 0.137, 8.3, 13.7]
        ]
    };

    const familyColor = fam => (
        fam === 'claude' ? C.claude :
        fam === 'gpt' ? C.navy :
        fam === 'gemini' ? C.gemini : C.sand
    );

    /* Fig. 1 — Refusal sessions alongside leaderboard pass rates. */
    function renderRefusals(el) {
        const svg = make(el, 1000, 420, 'Refusal sessions and published leaderboard scores');
        const tip = makeTooltip(el);
        addTitle(svg, 'Refusals add cost while clean scores remain low', 22, 34);

        const lx0 = 205, lx1 = 515, lmax = 35;
        const rx0 = 635, rx1 = 925, rmax = 22;
        const oy = 122, step = 54;
        const sxL = v => lx0 + v / lmax * (lx1 - lx0);
        const sxR = v => rx0 + v / rmax * (rx1 - rx0);
        const baseY = oy + step * (DATA.refusals.length - 1);

        text(svg, lx0, oy - 36, 'CLASSIFIER REFUSAL RATE (%)', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });
        text(svg, rx0, oy - 36, 'LEADERBOARD PASS RATE (REFUSALS EXCLUDED)', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });

        for (let v = 0; v <= lmax; v += 5) {
            svgEl('line', { x1: sxL(v), y1: oy - 22, x2: sxL(v), y2: baseY + 24, class: 'chart-grid' }, svg);
            text(svg, sxL(v), baseY + 42, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
        }
        for (let v = 0; v <= 20; v += 5) {
            svgEl('line', { x1: sxR(v), y1: oy - 22, x2: sxR(v), y2: baseY + 24, class: 'chart-grid' }, svg);
            text(svg, sxR(v), baseY + 42, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
        }

        DATA.refusals.forEach(([name, rate, lo, hi, k, n, iss, sol, isLegacy], i) => {
            const y = oy + i * step;
            text(svg, lx0 - 16, y + 5, name, 'chart-label', { 'text-anchor': 'end' });
            const span = svgEl('line', {
                x1: sxL(lo), y1: y, x2: sxL(hi), y2: y,
                stroke: C.peach, 'stroke-width': 7, 'stroke-linecap': 'round'
            }, svg);
            animatePath(span, i * 90);
            const dot = svgEl('circle', { cx: sxL(rate), cy: y, r: 7.5, fill: C.red, style: 'cursor:pointer' }, svg);
            animateMark(dot, i * 90 + 180, 'dot');
            dot.addEventListener('mousemove', e => tip.show(e, name.replace('*', ''), [
                `Refused: ${k} / ${n} logged runs (${rate.toFixed(1)}%)`,
                `95% Wilson CI: ${lo.toFixed(1)}%–${hi.toFixed(1)}%`
            ]));
            dot.addEventListener('mouseleave', () => tip.hide());
            text(svg, lx1 + 12, y + 4, `${rate.toFixed(1)}% (${k}/${n})`, 'chart-value', { 'font-size': 12 });

            const bwI = Math.max(2, iss / rmax * (rx1 - rx0));
            const bwS = Math.max(2, sol / rmax * (rx1 - rx0));
            const b1 = svgEl('rect', { x: rx0, y: y - 13, width: bwI, height: 11, rx: 2, fill: C.navy, opacity: isLegacy ? '0.68' : '1', class: 'chart-hbar', style: 'cursor:pointer' }, svg);
            const b2 = svgEl('rect', { x: rx0, y: y + 2, width: bwS, height: 11, rx: 2, fill: C.paleBlue, opacity: isLegacy ? '0.72' : '1', class: 'chart-hbar', style: 'cursor:pointer' }, svg);
            animateMark(b1, i * 90 + 80, 'hbar');
            animateMark(b2, i * 90 + 140, 'hbar');
            [b1, b2].forEach(b => {
                b.addEventListener('mousemove', e => tip.show(e, `${name.replace('*', '')} (${isLegacy ? 'Final Published Snapshot' : 'First Evaluation Round'})`, [
                    `Issue: ${iss.toFixed(1)}%${isLegacy ? ' (historical)' : ' (round 1)'}`,
                    `Solution: ${sol.toFixed(1)}%${isLegacy ? ' (historical)' : ' (round 1)'}`
                ]));
                b.addEventListener('mouseleave', () => tip.hide());
            });
            text(svg, rx0 + bwI + 7, y - 4, `${iss.toFixed(1)}%`, 'chart-value', { 'font-size': 11.5 });
            text(svg, rx0 + bwS + 7, y + 11, `${sol.toFixed(1)}%`, 'chart-axis', { 'font-size': 11.5 });
        });
        centeredLegend(svg, [
            { label: 'Refusal rate (95% CI)', color: C.red },
            { label: 'Issue round 1 (clean)', color: C.navy },
            { label: 'Solution round 1 (clean)', color: C.paleBlue }
        ], 500, 404);
    }

    /* Fig. 2 — Tabbed: (a) Token usage vs pass rate, (b) Thinking token breakdown. */
    function renderCompute(el, tab = 'matched') {
        buildTabs(el, [
            { key: 'matched', label: 'Token Usage vs. Pass Rate' },
            { key: 'bloat', label: 'Thinking Token Breakdown' }
        ], tab, '', next => {
            renderCompute(el, next);
            el.classList.add('is-visible');
        });

        const tip = makeTooltip(el);
        if (tab === 'matched') {
            const svg = make(el, 1000, 390, 'Median thinking tokens vs clean pass rate on Issue tasks');
            addTitle(svg, 'Claude uses far more reasoning tokens per issue task', 22, 34);

            const rows = DATA.matchedCompute.filter(r => r[2] !== null);
            const lx0 = 200, lx1 = 540, lmax = 800;
            const rx0 = 635, rx1 = 915, rmax = 35;
            const oy = 96, step = 42;
            const baseY = oy + step * (rows.length - 1);

            text(svg, lx0, oy - 30, 'THINKING TOKENS (K)', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });
            text(svg, rx0, oy - 30, 'ISSUE PASS RATE (%)', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });

            for (let v = 0; v <= lmax; v += 200) {
                const x = lx0 + v / lmax * (lx1 - lx0);
                svgEl('line', { x1: x, y1: oy - 18, x2: x, y2: baseY + 18, class: 'chart-grid' }, svg);
                text(svg, x, baseY + 36, `${v}K`, 'chart-axis', { 'text-anchor': 'middle' });
            }
            for (let v = 0; v <= rmax; v += 10) {
                const x = rx0 + v / rmax * (rx1 - rx0);
                svgEl('line', { x1: x, y1: oy - 18, x2: x, y2: baseY + 18, class: 'chart-grid' }, svg);
                text(svg, x, baseY + 36, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
            }

            rows.forEach(([name, fam, thkK, pass, tier, min, perPass], i) => {
                const y = oy + i * step;
                const col = familyColor(fam);
                text(svg, lx0 - 14, y + 4, name, 'chart-label', { 'text-anchor': 'end' });
                const bwL = Math.max(4, thkK / lmax * (lx1 - lx0));
                const bL = svgEl('rect', { x: lx0, y: y - 9, width: bwL, height: 18, rx: 3, fill: col, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(bL, i * 65, 'hbar');
                text(svg, lx0 + bwL + 8, y + 4, `${thkK.toFixed(0)}K`, 'chart-value', { 'font-size': 12 });

                const bwR = Math.max(3, pass / rmax * (rx1 - rx0));
                const bR = svgEl('rect', { x: rx0, y: y - 9, width: bwR, height: 18, rx: 3, fill: fam === 'claude' ? C.peach : C.navy, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(bR, i * 65 + 90, 'hbar');
                text(svg, rx0 + bwR + 8, y + 4, `${pass.toFixed(1)}%`, 'chart-value', { 'font-size': 12 });

                [bL, bR].forEach(b => {
                    b.addEventListener('mousemove', e => tip.show(e, name, [
                        `Median thinking: ${thkK.toFixed(1)}K tokens (${min.toFixed(1)} min)`,
                        `Issue pass: ${pass.toFixed(1)}% · Tiered: ${tier.toFixed(3)}`,
                        perPass ? `Full-corpus thinking / pass: ${perPass.toFixed(2)}M tokens` : 'Claude Code harness peer'
                    ]));
                    b.addEventListener('mouseleave', () => tip.hide());
                });
            });
            centeredLegend(svg, [
                { label: 'Claude family (thinking)', color: C.claude },
                { label: 'GPT Codex (thinking)', color: C.navy }
            ], 500, 372);
        } else {
            const svg = make(el, 1000, 384, 'Share of thinking tokens in >=10K turns and read-only commands');
            addTitle(svg, 'About half of reasoning tokens follow read-only commands', 22, 34);

            const x0 = 215, x1 = 760, oy = 94, step = 56;
            const baseY = oy + step * (DATA.bloat.length - 1);
            for (let v = 0; v <= 100; v += 20) {
                const x = x0 + v / 100 * (x1 - x0);
                svgEl('line', { x1: x, y1: oy - 22, x2: x, y2: baseY + 22, class: 'chart-grid' }, svg);
                text(svg, x, baseY + 42, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
            }
            DATA.bloat.forEach(([name, in10k, triv, trivTurns, apiPct], i) => {
                const y = oy + i * step;
                text(svg, x0 - 16, y + 4, name, 'chart-label', { 'text-anchor': 'end' });
                const w1 = in10k / 100 * (x1 - x0);
                const w2 = triv / 100 * (x1 - x0);
                const b1 = svgEl('rect', { x: x0, y: y - 14, width: w1, height: 13, rx: 2, fill: C.navy, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                const b2 = svgEl('rect', { x: x0, y: y + 2, width: w2, height: 13, rx: 2, fill: C.claude, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(b1, i * 80, 'hbar');
                animateMark(b2, i * 80 + 80, 'hbar');
                text(svg, x0 + w1 + 8, y - 4, `${in10k.toFixed(1)}%`, 'chart-value', { 'font-size': 11.5 });
                text(svg, x0 + w2 + 8, y + 12, `${triv.toFixed(1)}%`, 'chart-value', { 'font-size': 11.5 });
                const tLabel = Number.isInteger(trivTurns) ? `${trivTurns}` : trivTurns.toFixed(1);
                [b1, b2].forEach(b => {
                    b.addEventListener('mousemove', e => tip.show(e, name, [
                        `Mean share in ≥10K single turns: ${in10k.toFixed(1)}%`,
                        `Mean share in read-only turns: ${triv.toFixed(1)}% (median ${tLabel} turns ≥10K)`,
                        `API thinking share of wall clock: ${apiPct.toFixed(1)}%`
                    ]));
                    b.addEventListener('mouseleave', () => tip.hide());
                });
            });
            centeredLegend(svg, [
                { label: 'output in ≥10K-token single turns', color: C.navy },
                { label: 'output on pure read-only turns (ls/sed/Read/Grep)', color: C.claude }
            ], 500, 366);
        }
    }

    /* Fig. 3 — Precision and recall across thinking-token ranges. */
    function renderOverthink(el) {
        const svg = make(el, 1000, 404, 'Entity precision and recall by reasoning-token quartile');
        const tip = makeTooltip(el);
        addTitle(svg, 'Higher token use coincides with weaker entity precision and recall', 22, 34);
        const x0 = 110, x1 = 870, y0 = 76, y1 = 308;
        const xs = DATA.quartiles.map((_, i) => x0 + (i + 0.5) * (x1 - x0) / 4);
        const syRate = v => y1 - v / 0.8 * (y1 - y0);

        [0, 0.2, 0.4, 0.6, 0.8].forEach(v => {
            const y = syRate(v);
            svgEl('line', { x1: x0, y1: y, x2: x1, y2: y, class: 'chart-grid' }, svg);
            text(svg, x0 - 14, y + 4, v.toFixed(1), 'chart-axis', { 'text-anchor': 'end' });
        });
        text(svg, 40, (y0 + y1) / 2, 'Precision / Recall', 'chart-axis', { 'text-anchor': 'middle', transform: `rotate(-90 40 ${(y0 + y1) / 2})` });
        svgEl('line', { x1: x0, y1: y1, x2: x1, y2: y1, class: 'chart-axis-line' }, svg);

        DATA.quartiles.forEach(([range, entP, entR, _wrong, tier, min], i) => {
            const cx = xs[i];
            text(svg, cx, y1 + 24, range, 'chart-x-label', { 'text-anchor': 'middle', 'font-weight': 600 });
            text(svg, cx, y1 + 43, `~${min} min`, 'chart-axis', { 'text-anchor': 'middle', 'font-size': 11.5 });
            const hit = svgEl('rect', { x: cx - 42, y: y0, width: 84, height: y1 - y0, fill: 'transparent', style: 'cursor:pointer' }, svg);
            hit.addEventListener('mousemove', e => tip.show(e, `${range} reasoning tokens`, [
                `Entity precision: ${entP.toFixed(3)} · Recall: ${entR.toFixed(3)}`,
                `Tiered score: ${tier.toFixed(3)} · Median duration: ${min} min`
            ]));
            hit.addEventListener('mouseleave', () => tip.hide());
        });

        const drawLine = (vals, otherVals, color, dashed, delay) => {
            const d = vals.map((v, i) => `${i === 0 ? 'M' : 'L'} ${xs[i]} ${syRate(v)}`).join(' ');
            const attrs = { d, stroke: color, 'stroke-width': 3.2, fill: 'none' };
            if (dashed) attrs['stroke-dasharray'] = '6 5';
            const path = svgEl('path', attrs, svg);
            if (!dashed) animatePath(path, delay);
            vals.forEach((v, i) => {
                const dot = svgEl('circle', { cx: xs[i], cy: syRate(v), r: 6.5, fill: color, stroke: '#fff', 'stroke-width': 2 }, svg);
                animateMark(dot, delay + i * 80, 'dot');
                const offset = v >= otherVals[i] ? -13 : 21;
                text(svg, xs[i], syRate(v) + offset, v.toFixed(2), 'chart-value', { 'text-anchor': 'middle', fill: color, 'font-weight': 700 });
            });
        };
        const pVals = DATA.quartiles.map(d => d[1]);
        const rVals = DATA.quartiles.map(d => d[2]);
        drawLine(pVals, rVals, C.navy, false, 180);
        drawLine(rVals, pVals, C.blue, true, 280);

        centeredLegend(svg, [
            { label: 'Entity precision', color: C.navy },
            { label: 'Entity recall', color: C.blue }
        ], 500, 386);
    }

    /* Fig. 4 — Diagnosis milestones from locating a component to explaining every defect. */
    function renderDiagnosis(el) {
        const svg = make(el, 1000, 438, 'Diagnosis milestones across models');
        const tip = makeTooltip(el);
        addTitle(svg, 'Claude often finds a bug, then stops short of the full cause', 22, 34);

        const x0 = 235, x1 = 850, max = 100, oy = 112, step = 92;
        const rows = [
            ['Relevant component named', 0, C.navy],
            ['All required defects', 1, C.blue],
            ['Every defect explained', 2, C.claude]
        ];
        for (let v = 0; v <= max; v += 20) {
            const x = x0 + v / max * (x1 - x0);
            svgEl('line', { x1: x, y1: oy - 20, x2: x, y2: oy + step * (DATA.cognitive.length - 1) + 30, class: 'chart-grid' }, svg);
            text(svg, x, oy + step * (DATA.cognitive.length - 1) + 48, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
        }
        const legendY = 408;
        rows.forEach(([label, _idx, color], j) => {
            const x = x0 + j * 205;
            svgEl('rect', { x, y: legendY - 10, width: 12, height: 12, rx: 2, fill: color }, svg);
            text(svg, x + 18, legendY, label, 'chart-legend-text');
        });

        DATA.cognitive.forEach(([name, fam, named, allComponents, allDefects, allLabel, defectLabel], i) => {
            const y = oy + i * step;
            text(svg, x0 - 16, y + 4, name, 'chart-label', { 'text-anchor': 'end' });
            [named, allComponents, allDefects].forEach((value, j) => {
                const color = rows[j][2];
                const barY = y - 26 + j * 22;
                const width = value / max * (x1 - x0);
                const bar = svgEl('rect', { x: x0, y: barY, width, height: 14, rx: 2, fill: color, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(bar, i * 70 + j * 55, 'hbar');
                const detail = j === 0 ? `${value.toFixed(1)}%` : (j === 1 ? `${value.toFixed(1)}% ` : `${value.toFixed(1)}%`);
                text(svg, x0 + width + 8, barY + 11, detail, 'chart-value', { 'font-size': 11.5 });
                bar.addEventListener('mousemove', e => tip.show(e, name, [
                    `Relevant component named: ${named.toFixed(1)}%`,
                    `All required components: ${allComponents.toFixed(1)}%`,
                    `Every defect explained: ${allDefects.toFixed(1)}%`
                ]));
                bar.addEventListener('mouseleave', () => tip.hide());
            });
        });
    }

    /* Fig. 5 — Solution analysis paralysis: first /workspace edit time & outcome stack. */
    function renderParalysis(el) {
        const svg = make(el, 1000, 390, 'Solution time to first workspace edit and run outcome distribution');
        const tip = makeTooltip(el);
        addTitle(svg, 'Claude delays its first edit', 22, 34);
        const lx0 = 185, lx1 = 485, lmax = 120;
        const rx0 = 595, rx1 = 945;
        const oy = 112, step = 42;
        const baseY = oy + step * (DATA.paralysis.length - 1);

        text(svg, lx0, oy - 30, 'MINUTES TO FIRST EDIT', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });
        text(svg, rx0, oy - 30, 'SOLUTION OUTCOMES', 'chart-axis', { 'font-weight': 700, 'font-size': 11 });

        for (let v = 0; v <= lmax; v += 30) {
            const x = lx0 + v / lmax * (lx1 - lx0);
            svgEl('line', { x1: x, y1: oy - 18, x2: x, y2: baseY + 18, class: 'chart-grid' }, svg);
            text(svg, x, baseY + 36, `${v}m`, 'chart-axis', { 'text-anchor': 'middle' });
        }
        [0, 25, 50, 75, 100].forEach(v => {
            const x = rx0 + v / 100 * (rx1 - rx0);
            text(svg, x, baseY + 36, `${v}%`, 'chart-axis', { 'text-anchor': 'middle' });
        });

        DATA.paralysis.forEach(([name, fam, min1, pct1, pass, to, noImp, neverEd], i) => {
            const y = oy + i * step;
            text(svg, lx0 - 14, y + 4, name, 'chart-label', { 'text-anchor': 'end' });
            const bw = min1 / lmax * (lx1 - lx0);
            const b = svgEl('rect', { x: lx0, y: y - 10, width: bw, height: 20, rx: 3, fill: familyColor(fam), class: 'chart-hbar', style: 'cursor:pointer' }, svg);
            animateMark(b, i * 70, 'hbar');
            text(svg, lx0 + bw + 8, y + 4, `${min1.toFixed(1)}m (${pct1.toFixed(0)}%)`, 'chart-value', { 'font-size': 11.5 });

            const other = Math.max(0, 100 - pass - to - noImp);
            let cx = rx0;
            const segs = [[pass, C.navy, 'Pass'], [to, C.red, '4h Timeout'], [noImp, C.sand, 'Clean, no improvement'], [other, C.stone, 'Refusal / other']];
            segs.forEach(([val, col], j) => {
                if (val <= 0) return;
                const sw = val / 100 * (rx1 - rx0);
                const r = svgEl('rect', { x: cx, y: y - 10, width: sw, height: 20, fill: col, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(r, i * 70 + j * 40, 'hbar');
                if (sw > 36 && j < 2) text(svg, cx + sw / 2, y + 4, `${val.toFixed(0)}%`, 'chart-stack-label', { 'font-size': 11.5 });
                r.addEventListener('mousemove', e => tip.show(e, name, [
                    `First /workspace edit: ${min1.toFixed(1)} min (${pct1.toFixed(1)}% into run)`,
                    `Pass: ${pass.toFixed(1)}% · 4h Timeout: ${to.toFixed(1)}% · No improvement: ${noImp.toFixed(1)}%`,
                    `Never edited /workspace: ${neverEd.toFixed(1)}%`
                ]));
                r.addEventListener('mouseleave', () => tip.hide());
                cx += sw;
            });
            b.addEventListener('mousemove', e => tip.show(e, name, [
                `Median time to first /workspace edit: ${min1.toFixed(1)} min`,
                `Position in run: ${pct1.toFixed(1)}% · Never edited: ${neverEd.toFixed(1)}%`
            ]));
            b.addEventListener('mouseleave', () => tip.hide());
        });

        centeredLegend(svg, [
            { label: 'Passed', color: C.navy },
            { label: '4h Timeout', color: C.red },
            { label: 'Finished cleanly, no improvement', color: C.sand },
            { label: 'Refusal / other', color: C.stone }
        ], 500, 370);
    }

    /* Fig. 6 — Tabbed: (a) By failure category (Infra collapse), (b) Refusal-prone vs Safe tasks. */
    function renderAsymmetry(el, tab = 'category') {
        buildTabs(el, [
            { key: 'category', label: 'By Failure Category (Infra Collapse)' },
            { key: 'refusal', label: 'Refused Tasks vs. Safe Tasks' }
        ], tab, '', next => {
            renderAsymmetry(el, next);
            el.classList.add('is-visible');
        });

        const tip = makeTooltip(el);
        if (tab === 'category') {
            const svg = make(el, 1000, 350, 'Claude 5.6 models vs GPT-6.2-Astra pass rates across four RL failure categories');
            addTitle(svg, 'Infrastructure bugs show the widest score gap', 22, 34);
            text(svg, 22, 58, 'Clean Issue pass rates across failure categories.', 'chart-axis');

            const x0 = 185, x1 = 760, maxV = 1.0, oy = 112, step = 48;
            const categoryRows = DATA.categories.filter(([cat]) => cat !== 'Data' && cat !== 'Configuration');
            const baseY = oy + step * (categoryRows.length - 1);
            [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
                const x = x0 + v / maxV * (x1 - x0);
                svgEl('line', { x1: x, y1: oy - 20, x2: x, y2: baseY + 20, class: 'chart-grid' }, svg);
                text(svg, x, baseY + 38, v.toFixed(1), 'chart-axis', { 'text-anchor': 'middle' });
            });

            categoryRows.forEach(([cat, cTier, gTier, cPass, gPass, cN, gN], i) => {
                const y = oy + i * step;
                const isInfra = cat === 'Infrastructure';
                text(svg, x0 - 16, y + 4, cat, 'chart-label', { 'text-anchor': 'end', 'font-weight': isInfra ? 700 : 400, fill: isInfra ? C.red : '#53616b' });
                const wC = Math.max(2, cTier / maxV * (x1 - x0));
                const wG = Math.max(2, gTier / maxV * (x1 - x0));
                const bC = svgEl('rect', { x: x0, y: y - 13, width: wC, height: 12, rx: 2, fill: C.claude, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                const bG = svgEl('rect', { x: x0, y: y + 1, width: wG, height: 12, rx: 2, fill: C.navy, class: 'chart-hbar', style: 'cursor:pointer' }, svg);
                animateMark(bC, i * 75, 'hbar');
                animateMark(bG, i * 75 + 75, 'hbar');
                if (cPass === 0 && gPass === 0) {
                    text(svg, x0 + 7, y + 4, '0.0%', 'chart-axis', { 'font-size': 11.5 });
                } else {
                    text(svg, x0 + wC + 7, y - 6, `${cPass.toFixed(1) + "%"}`, 'chart-value', { 'font-size': 11.5 });
                    text(svg, x0 + wG + 7, y + 15, `${gPass.toFixed(1) + "%"}`, 'chart-axis', { 'font-size': 11.5 });
                }
                [bC, bG].forEach(b => {
                    b.addEventListener('mousemove', e => tip.show(e, cat, [
                        `Claude 5.6 models (n=${cN}): tiered ${cTier.toFixed(3)}, pass ${cPass.toFixed(1)}%`,
                        `GPT-6.2-Astra (n=${gN}): tiered ${gTier.toFixed(3)}, pass ${gPass.toFixed(1)}%`
                    ]));
                    b.addEventListener('mouseleave', () => tip.hide());
                });
            });
            centeredLegend(svg, [
                { label: 'Claude 5.6 models', color: C.claude },
                { label: 'GPT-6.2-Astra', color: C.navy }
            ], 500, 330);
        } else {
            const svg = make(el, 1000, 310, 'Tiered score on 12 earlier-refusal tasks vs 51 other tasks');
            addTitle(svg, 'Earlier refusals do not explain the score gap', 22, 34);
            text(svg, 22, 58, 'Issue score on 12 earlier-refusal tasks versus 51 other tasks.', 'chart-axis');

            const x0 = 205, x1 = 765, maxV = 0.9, oy = 108, step = 36;
            const baseY = oy + step * (DATA.refusalShift.length - 1);
            [0, 0.2, 0.4, 0.6, 0.8].forEach(v => {
                const x = x0 + v / maxV * (x1 - x0);
                svgEl('line', { x1: x, y1: oy - 16, x2: x, y2: baseY + 18, class: 'chart-grid' }, svg);
                text(svg, x, baseY + 36, v.toFixed(1), 'chart-axis', { 'text-anchor': 'middle' });
            });

            DATA.refusalShift.forEach(([name, fam, refT, safeT, refP, safeP], i) => {
                const y = oy + i * step;
                const xSafe = x0 + safeT / maxV * (x1 - x0);
                const xRef = x0 + refT / maxV * (x1 - x0);
                const delta = refT - safeT;
                const col = delta < -0.05 ? C.red : (delta > 0.05 ? C.navy : C.muted);
                text(svg, x0 - 16, y + 4, name, 'chart-label', { 'text-anchor': 'end' });
                const seg = svgEl('line', { x1: xSafe, y1: y, x2: xRef, y2: y, stroke: col, 'stroke-width': 3.5, 'stroke-linecap': 'round' }, svg);
                animatePath(seg, i * 60);
                const dSafe = svgEl('circle', { cx: xSafe, cy: y, r: 5.5, fill: '#fff', stroke: C.ink, 'stroke-width': 2, style: 'cursor:pointer' }, svg);
                const dRef = svgEl('circle', { cx: xRef, cy: y, r: 6.5, fill: col, style: 'cursor:pointer' }, svg);
                animateMark(dSafe, i * 60 + 80, 'dot');
                animateMark(dRef, i * 60 + 130, 'dot');

                const sign = delta >= 0 ? '+' : '−';
                text(svg, 790, y + 4, `${sign}${Math.abs(delta).toFixed(3)}  (${refP.toFixed(0)}% vs ${safeP.toFixed(0)}%)`, 'chart-value', { 'font-size': 11.5, fill: col });

                [dSafe, dRef, seg].forEach(n => {
                    n.addEventListener('mousemove', e => tip.show(e, name, [
                        `Refused tasks: tiered ${refT.toFixed(3)} (pass ${refP.toFixed(1)}%)`,
                        `Never-refused tasks: tiered ${safeT.toFixed(3)} (pass ${safeP.toFixed(1)}%)`,
                        `Shift (Refusal − Safe): ${sign}${Math.abs(delta).toFixed(3)}`
                    ]));
                    n.addEventListener('mouseleave', () => tip.hide());
                });
            });
            centeredLegend(svg, [
                { label: 'Higher on refused tasks', color: C.navy },
                { label: 'Lower on refused tasks', color: C.red },
                { label: 'Never-refused baseline (hollow)', color: C.ink }
            ], 500, 290);
        }
    }

    const renderers = {
        'fig-refusals': renderRefusals,
        'fig-compute': renderCompute,
        'fig-overthink': renderOverthink,
        'fig-diagnosis': renderDiagnosis,
        'fig-paralysis': renderParalysis,
        'fig-asymmetry': renderAsymmetry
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
        if (!('IntersectionObserver' in window)) {
            charts.forEach(c => c.classList.add('is-visible'));
            return;
        }
        const io = new IntersectionObserver(entries => entries.forEach(e => animateChart(e.target, e.isIntersecting)), { threshold: .15, rootMargin: '0px 0px -6% 0px' });
        charts.forEach(chart => io.observe(chart));

        const progress = document.querySelector('.blog-progress span');
        const updateProgress = () => {
            const max = document.documentElement.scrollHeight - window.innerHeight;
            if (progress) progress.style.width = `${max > 0 ? window.scrollY / max * 100 : 0}%`;
        };
        addEventListener('scroll', updateProgress, { passive: true });
        updateProgress();

        const ci = new IntersectionObserver((entries, observer) => entries.forEach(e => {
            if (!e.isIntersecting) return;
            const target = Number(e.target.dataset.count), suffix = e.target.dataset.suffix || '', start = performance.now();
            const tick = now => {
                const t = Math.min((now - start) / 720, 1);
                e.target.textContent = Math.round((1 - Math.pow(1 - t, 3)) * target).toLocaleString() + suffix;
                if (t < 1) requestAnimationFrame(tick);
            };
            requestAnimationFrame(tick);
            observer.unobserve(e.target);
        }), { threshold: .65 });
        document.querySelectorAll('[data-count]').forEach(c => ci.observe(c));

        const toc = [...document.querySelectorAll('.blog-toc a')];
        const headings = toc.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
        const ti = new IntersectionObserver(es => es.forEach(e => {
            if (e.isIntersecting) toc.forEach(a => a.classList.toggle('is-active', a.getAttribute('href') === `#${e.target.id}`));
        }), { rootMargin: '-18% 0px -68% 0px' });
        headings.forEach(h => ti.observe(h));
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
