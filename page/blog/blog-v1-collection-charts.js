/* Interactive figures for the AutoRLBench v1.0 Task Collection post. */
(() => {
    'use strict';

    const NS = 'http://www.w3.org/2000/svg';
    const REDUCE = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const C = {
        ink: '#243447', muted: '#68727c', grid: '#dce5e8', navy: '#174f86', blue: '#3d82b7',
        sky: '#6DADD1', warm: '#d86f58', peach: '#f2a07e', sand: '#ddd8ce', white: '#fbfaf8'
    };

    // Snapshot as of 29 December 2026.
    const COLLECTION_DATA = {
        submissions: { total: 345, githubPr: 201, googleForm: 144, kept: 76, publicTotal: 23, heldoutTotal: 53 },
        tracks: [
            { label: 'Issue-only', total: 50, publicCount: 11, heldoutCount: 39 },
            { label: 'Issue + Solution', total: 24, publicCount: 11, heldoutCount: 13 },
            { label: 'Solution-only', total: 2, publicCount: 1, heldoutCount: 1 }
        ],
        categories: [
            ['Algorithm', 30, 30, 11],
            ['Infrastructure', 27, 27, 9],
            ['Configuration', 5, 5, 0],
            ['Reward', 5, 4, 2],
            ['Environment', 5, 4, 2],
            ['Data', 4, 4, 2]
        ],
        domains: [
            ['Math & Logic', 39],
            ['Agentic & Tool Use', 12],
            ['Robotics', 10],
            ['Code & SQL', 6],
            ['CUA / GUI', 4],
            ['Multi-Agent', 2],
            ['Question Answering', 2],
            ['Alignment', 1]
        ]
    };

    const svgEl = (tag, attrs, parent) => {
        const node = document.createElementNS(NS, tag);
        if (attrs) Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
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
    const animateMark = (node, delay = 0, mode = 'pop') => {
        node.style.setProperty('--delay', `${delay}ms`);
        node.classList.add(`chart-${mode}`);
    };
    const polar = (cx, cy, radius, angle) => [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
    const sectorPath = (cx, cy, radius, start, end) => {
        const [sx, sy] = polar(cx, cy, radius, start);
        const [ex, ey] = polar(cx, cy, radius, end);
        const large = end - start > Math.PI ? 1 : 0;
        return `M ${cx} ${cy} L ${sx} ${sy} A ${radius} ${radius} 0 ${large} 1 ${ex} ${ey} Z`;
    };
    const pieTextColor = hex => {
        const value = hex.replace('#', '');
        const rgb = [0, 2, 4].map(o => parseInt(value.slice(o, o + 2), 16) / 255);
        const lin = rgb.map(ch => ch <= 0.04045 ? ch / 12.92 : Math.pow((ch + 0.055) / 1.055, 2.4));
        return (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) > 0.245 ? C.ink : '#fff';
    };

    function showTip(mount, lines, ev) {
        let tip = mount.querySelector('.chart-bar-tip');
        if (!tip) {
            tip = document.createElement('div');
            tip.className = 'chart-bar-tip';
            tip.setAttribute('role', 'tooltip');
            mount.appendChild(tip);
        }
        tip.textContent = '';
        lines.forEach((line, i) => {
            const node = document.createElement(i === 0 ? 'strong' : 'span');
            node.textContent = line;
            tip.appendChild(node);
        });
        tip.setAttribute('aria-hidden', 'false');
        tip.classList.add('is-open');
        const box = mount.getBoundingClientRect();
        const tx = ev.clientX - box.left + mount.scrollLeft;
        const ty = ev.clientY - box.top + mount.scrollTop;
        const maxLeft = mount.scrollWidth - tip.offsetWidth - 8;
        tip.style.left = Math.min(Math.max(tx + 14, 6), Math.max(maxLeft, 6)) + 'px';
        tip.style.top = Math.max(ty - tip.offsetHeight - 12, 4) + 'px';
    }

    function hideTip(mount) {
        const tip = mount.querySelector('.chart-bar-tip');
        if (tip) {
            tip.classList.remove('is-open');
            tip.setAttribute('aria-hidden', 'true');
        }
    }

    /* Fig. 1 — Unified AutoRLBench v1.0 Overview:
     * (a) Failure Categories, (b) Application Domains,
     * (c) Task Collection (345 -> 76) + Track Breakdown (Issue-only / Issue + Solution / Solution-only). */
    function renderOverview(el) {
        const s = COLLECTION_DATA.submissions;
        const svg = make(
            el, 1000, 412,
            `AutoRLBench v1.0 overview: six failure categories, eight application domains, ${s.total} submissions (${s.githubPr} GitHub PR, ${s.googleForm} Google Form) curated into ${s.kept} tasks (50 Issue-only, 24 Issue + Solution, 2 Solution-only)`
        );
        const catColors = ['#104680', '#317CB7', '#6DADD1', '#F6B293', '#DC6D57', '#6D011F'];
        const domColors = ['#104680', '#317CB7', '#6DADD1', '#B6D7E8', '#F6B293', '#DC6D57', '#AD383B', '#6D011F'];

        const bindTip = (node, lines) => {
            const onMove = ev => showTip(el, lines, ev);
            node.addEventListener('mouseenter', onMove);
            node.addEventListener('mousemove', onMove);
            node.addEventListener('mouseleave', () => hideTip(el));
        };

        const drawPiePanel = (title, items, colors, cx, cy, r, legendX, legendY, cols, idx, extraTip) => {
            text(svg, cx, 28, title, 'chart-title', { 'text-anchor': 'middle', style: 'font-size:18.5px;' });
            const total = items.reduce((sum, it) => sum + it[1], 0);
            let angle = -Math.PI / 2;
            items.forEach((item, i) => {
                const [label, count] = item;
                const end = angle + (count / total) * Math.PI * 2;
                const col = colors[i % colors.length];
                const wedge = svgEl('path', {
                    d: sectorPath(cx, cy, r, angle, end), fill: col,
                    stroke: C.white, 'stroke-width': 2, class: 'chart-wedge'
                }, svg);
                wedge.style.setProperty('--delay', `${idx * 150 + i * 50}ms`);

                const lines = [label, `${count} of ${total} tasks (${(count / total * 100).toFixed(1)}%)`];
                if (extraTip) lines.push(extraTip(item));
                bindTip(wedge, lines);

                const share = count / total;
                if (share >= 0.085) {
                    const mid = (angle + end) / 2;
                    const [tx, ty] = polar(cx, cy, r * 0.58, mid);
                    const vl = text(svg, tx, ty, `${(share * 100).toFixed(0)}%`, 'chart-pie-value', { style: 'pointer-events:none;' });
                    vl.style.fill = pieTextColor(col);
                }

                const colIdx = i % cols;
                const rowIdx = Math.floor(i / cols);
                const lx = legendX + colIdx * (cols === 2 ? 154 : 160);
                const ly = legendY + rowIdx * 19;
                svgEl('rect', { x: lx, y: ly - 8, width: 9, height: 9, rx: 1.5, fill: col }, svg);
                text(svg, lx + 14, ly, `${label} (${count})`, 'chart-pie-label');
                angle = end;
            });
        };

        drawPiePanel(
            '(a) Failure Categories', COLLECTION_DATA.categories, catColors,
            156, 152, 88, 22, 288, 2, 0,
            it => `Issue: ${it[2]} · Solution: ${it[3]}`
        );
        drawPiePanel(
            '(b) Application Domains', COLLECTION_DATA.domains, domColors,
            476, 152, 88, 326, 288, 2, 1
        );

        // (c) Task Collection & Track Breakdown
        const sx = 668, sw = 310;
        text(svg, sx + sw / 2, 28, '(c) Task Collection', 'chart-title', { 'text-anchor': 'middle', style: 'font-size:18.5px;' });

        // Top block: 345 received (201 PR + 144 Form) -> 76 kept (22.0%)
        const pctKept = ((s.kept / s.total) * 100).toFixed(1);
        text(svg, sx, 60, 'Community submissions', 'chart-label', { 'font-weight': '600', style: `fill:${C.ink};font-size:12.5px;` });
        const fullBarW = 258;
        const prW = (s.githubPr / s.total) * fullBarW;
        const formW = fullBarW - prW;
        const keptW = (s.kept / s.total) * fullBarW;

        const rPr = svgEl('rect', { x: sx, y: 70, width: prW, height: 22, rx: 3, fill: C.navy, class: 'chart-hbar' }, svg);
        animateMark(rPr, 300, 'hbar');
        const rForm = svgEl('rect', { x: sx + prW + 1.5, y: 70, width: formW - 1.5, height: 22, rx: 3, fill: C.sky, class: 'chart-hbar' }, svg);
        animateMark(rForm, 360, 'hbar');
        text(svg, sx + prW / 2, 85, `PR · ${s.githubPr}`, 'chart-value', { 'text-anchor': 'middle', 'font-weight': '600', style: 'fill:#fff;font-size:10.5px;pointer-events:none;' });
        text(svg, sx + prW + 1.5 + (formW - 1.5) / 2, 85, `Form · ${s.googleForm}`, 'chart-value', { 'text-anchor': 'middle', 'font-weight': '600', style: `fill:${C.ink};font-size:10.5px;pointer-events:none;` });
        text(svg, sx + fullBarW + 8, 85, String(s.total), 'chart-value', { 'font-weight': '700', style: `fill:${C.ink};font-size:12px;` });
        bindTip(rPr, ['GitHub Pull Requests', `${s.githubPr} of ${s.total} submissions (58.3%)`]);
        bindTip(rForm, ['Anonymous Google Form', `${s.googleForm} of ${s.total} submissions (41.7%)`]);

        svgEl('rect', { x: sx, y: 100, width: fullBarW, height: 22, rx: 3, fill: '#ece8e0' }, svg);
        const rKept = svgEl('rect', { x: sx, y: 100, width: keptW, height: 22, rx: 3, fill: C.ink, class: 'chart-hbar' }, svg);
        animateMark(rKept, 420, 'hbar');
        text(svg, sx + keptW + 8, 115, `${s.kept} kept (${pctKept}%)`, 'chart-value', { 'font-weight': '700', style: `fill:${C.ink};font-size:12px;` });
        bindTip(rKept, ['Retained after review', `${s.kept} of ${s.total} submissions (${pctKept}%)`, `Public: ${s.publicTotal} · Held-out: ${s.heldoutTotal}`]);

        svgEl('line', { x1: sx, y1: 138, x2: sx + sw, y2: 138, stroke: C.grid, 'stroke-width': 1 }, svg);

        // Bottom block: Track breakdown (Issue-only / Issue + Solution / Solution-only) split by Public vs. Held-out
        text(svg, sx, 160, 'Track breakdown (76 tasks)', 'chart-label', { 'font-weight': '600', style: `fill:${C.ink};font-size:12.5px;` });

        const maxT = 52;
        const barMaxW = sw;
        COLLECTION_DATA.tracks.forEach((tr, i) => {
            const topY = 180 + i * 50;
            const pct = ((tr.total / s.kept) * 100).toFixed(1);
            text(svg, sx, topY, tr.label, 'chart-label', { 'font-weight': '600', style: `fill:${C.ink};font-size:11.5px;` });
            text(svg, sx + sw, topY, `${tr.total} (${pct}%)`, 'chart-value', { 'text-anchor': 'end', 'font-weight': '700', style: `fill:${C.ink};font-size:11.5px;` });

            const barY = topY + 7, barH = 18;
            svgEl('rect', { x: sx, y: barY, width: barMaxW, height: barH, rx: 3, fill: '#f0ede6' }, svg);
            const wPub = Math.max((tr.publicCount / maxT) * barMaxW, 4);
            const wHo = Math.max((tr.heldoutCount / maxT) * barMaxW, 4);
            const b1 = svgEl('rect', { x: sx, y: barY, width: wPub, height: barH, rx: 3, fill: C.navy, class: 'chart-hbar' }, svg);
            animateMark(b1, 480 + i * 80, 'hbar');
            const b2 = svgEl('rect', { x: sx + wPub + 1.5, y: barY, width: wHo, height: barH, rx: 3, fill: C.peach, class: 'chart-hbar' }, svg);
            animateMark(b2, 540 + i * 80, 'hbar');

            if (wPub >= 22) text(svg, sx + wPub / 2, barY + 12.5, String(tr.publicCount), 'chart-value', { 'text-anchor': 'middle', 'font-weight': '600', style: 'fill:#fff;font-size:10px;pointer-events:none;' });
            if (wHo >= 22) text(svg, sx + wPub + 1.5 + wHo / 2, barY + 12.5, String(tr.heldoutCount), 'chart-value', { 'text-anchor': 'middle', 'font-weight': '600', style: `fill:${C.ink};font-size:10px;pointer-events:none;` });

            const tipLines = [tr.label, `${tr.total} of ${s.kept} tasks (${pct}%)`, `Public: ${tr.publicCount} · Held-out: ${tr.heldoutCount}`];
            bindTip(b1, tipLines);
            bindTip(b2, tipLines);
        });

        text(svg, sx, 332, 'Track totals: 74 Issue (22/52) · 26 Solution (12/14)', 'chart-pie-label', { style: 'fill:#53616b;font-size:10.8px;' });

        svgEl('rect', { x: sx, y: 350, width: 10, height: 10, rx: 2, fill: C.navy }, svg);
        text(svg, sx + 15, 359, 'Public (23 total)', 'chart-pie-label', { style: 'font-size:11px;' });
        svgEl('rect', { x: sx + 132, y: 350, width: 10, height: 10, rx: 2, fill: C.peach }, svg);
        text(svg, sx + 147, 359, 'Held-out (53 total)', 'chart-pie-label', { style: 'font-size:11px;' });
    }

    /* Fig. 2 — Five-stage task collection & review pipeline (paper Fig. 3 style). */
    function renderReviewPipeline(el) {
        const W = 1000, H = 266;
        const svg = make(el, W, H, 'Five-stage AutoRLBench review pipeline: Failed RL Run, Task Setup, Review, Sanitize, and AutoRLBench Task');
        const defs = svgEl('defs', {}, svg);
        const mk = svgEl('marker', { id: 'rev-arrow', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '6', markerHeight: '6', orient: 'auto' }, defs);
        svgEl('path', { d: 'M 0 1 L 9 5 L 0 9 z', fill: '#7f8f9b' }, mk);
        const mkFail = svgEl('marker', { id: 'rev-arrow-fail', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '6', markerHeight: '6', orient: 'auto' }, defs);
        svgEl('path', { d: 'M 0 1 L 9 5 L 0 9 z', fill: '#c98882' }, mkFail);

        const stages = [
            {
                num: '1', x: 102, title: 'Failed RL Run',
                fill: '#d9e6f2', stroke: '#4d7ba3', numBg: '#eef4f9', numCol: '#3c678d', r: 44,
                sub1: 'Code, configs, logs, root cause', sub2: '345 submissions', boldSub2: true,
                tip: ['1. Failed RL Run', '201 GitHub PRs + 144 Google Form proposals', 'Real RL training failures with code, configs, logs, and root cause']
            },
            {
                num: '2', x: 300, title: 'Task Setup',
                fill: '#6093bd', stroke: '#32638c', numBg: '#e7f0f8', numCol: '#2e5d84', r: 44,
                sub1: 'Containerize & package', sub2: 'Pin assets (prepare.sh)', boldSub2: false,
                tip: ['2. Task Setup', 'Containerize in a shared image via prepare.sh', 'Pin base models, datasets, and dependencies (public reproduction for proposals)']
            },
            {
                num: '3', x: 500, title: 'Review',
                fill: '#6e9ec2', stroke: '#32638c', numBg: '#e7f0f8', numCol: '#2e5d84', r: 52,
                sub1: '', sub2: '', boldSub2: false,
                tip: ['3. Manual Review', 'Screen out trivial crashes / syntax errors', 'Reproduce failure & fix (drop Solution if rerun > 10 GPU-hours)']
            },
            {
                num: '4', x: 700, title: 'Sanitize',
                fill: '#d58c6c', stroke: '#b36647', numBg: '#faede6', numCol: '#9f5234', r: 44,
                sub1: 'Remove leakage', sub2: 'Seal reference & verifier', boldSub2: false,
                tip: ['4. Sanitize', 'Strip task IDs, leaked comments, and eval scripts from workspace', 'Seal hidden reference answers and grading scripts']
            },
            {
                num: '5', x: 898, title: 'AutoRLBench Task',
                fill: '#b8463e', stroke: '#8c2d27', numBg: '#f8e6e5', numCol: '#8c2d27', r: 44,
                sub1: 'Visible: Workspace & prompt', sub2: '76 tasks · 74 Issue · 26 Solution', boldSub2: true,
                tip: ['5. AutoRLBench v1.0 Task', '76 verified tasks (23 public · 53 held-out)', '50 Issue-only · 24 Issue + Solution · 2 Solution-only']
            }
        ];

        const cy = 126;

        [[150, 250], [348, 444], [556, 650], [748, 848]].forEach(([x1, x2], i) => {
            const p = svgEl('line', {
                x1, y1: cy, x2, y2: cy,
                stroke: i === 2 ? '#8ba2b3' : '#96a5b0',
                'stroke-width': 1.8,
                'stroke-dasharray': i === 2 ? '4 3' : '',
                'marker-end': 'url(#rev-arrow)'
            }, svg);
            animateMark(p, 120 + i * 70, 'pop');
        });
        text(svg, 603, cy - 9, 'Pass', 'chart-axis', { 'text-anchor': 'middle', 'font-style': 'italic', style: 'fill:#4b667a;font-size:11.5px;' });

        const failPath = svgEl('path', {
            d: `M 500 ${cy + 54} L 500 236 L 542 236`,
            fill: 'none', stroke: '#c98882', 'stroke-width': 1.7, 'stroke-dasharray': '4 3',
            'marker-end': 'url(#rev-arrow-fail)'
        }, svg);
        animateMark(failPath, 340, 'pop');
        text(svg, 488, 218, 'Fail', 'chart-axis', { 'text-anchor': 'end', 'font-style': 'italic', style: 'fill:#9a4038;font-size:11.5px;' });

        const dropG = svgEl('g', { class: 'chart-cell', style: 'cursor: default;' }, svg);
        animateMark(dropG, 380, 'pop');
        svgEl('rect', { x: 548, y: 221, width: 126, height: 28, rx: 14, fill: '#f6e4e2', stroke: '#d6a49f', 'stroke-width': 1.2 }, dropG);
        text(dropG, 611, 239, 'Dropped (269)', 'chart-label', { 'text-anchor': 'middle', 'font-weight': '600', style: 'fill:#8c352f;font-size:12px;' });
        const dropMove = ev => showTip(el, ['Filtered out (269 submissions)', 'Trivial crashes, unclear root cause, or failed reproduction'], ev);
        dropG.addEventListener('mouseenter', dropMove);
        dropG.addEventListener('mousemove', dropMove);
        dropG.addEventListener('mouseleave', () => hideTip(el));

        stages.forEach((st, idx) => {
            const g = svgEl('g', { class: 'chart-cell', style: 'cursor: default;' }, svg);
            animateMark(g, idx * 80, 'pop');

            svgEl('circle', { cx: st.x, cy: 24, r: 11, fill: st.numBg, stroke: st.stroke, 'stroke-width': 1.1 }, g);
            text(g, st.x, 28, st.num, 'chart-value', { 'text-anchor': 'middle', 'font-weight': '700', style: `fill:${st.numCol};font-size:11.5px;` });
            text(g, st.x, 54, st.title, 'chart-label', { 'text-anchor': 'middle', 'font-weight': '700', style: `fill:${C.ink};font-size:14px;` });
            svgEl('circle', { cx: st.x, cy, r: st.r, fill: st.fill, stroke: st.stroke, 'stroke-width': 1.6 }, g);

            if (idx === 0) {
                svgEl('rect', { x: st.x - 22, y: cy - 16, width: 44, height: 32, rx: 4, fill: '#f7fbff', stroke: '#32638c', 'stroke-width': 1.5 }, g);
                svgEl('line', { x1: st.x - 22, y1: cy - 7, x2: st.x + 22, y2: cy - 7, stroke: '#32638c', 'stroke-width': 1.2 }, g);
                text(g, st.x, cy + 10, '</>', 'chart-value', { 'text-anchor': 'middle', 'font-weight': '700', style: 'fill:#244c6e;font-size:13px;font-family:SFMono-Regular,Consolas,monospace;' });
            } else if (idx === 1) {
                svgEl('path', { d: `M ${st.x - 20} ${cy - 8} L ${st.x} ${cy - 18} L ${st.x + 20} ${cy - 8} L ${st.x + 20} ${cy + 12} L ${st.x} ${cy + 22} L ${st.x - 20} ${cy + 12} Z`, fill: 'none', stroke: '#fff', 'stroke-width': 1.8, 'stroke-linejoin': 'round' }, g);
                svgEl('path', { d: `M ${st.x - 20} ${cy - 8} L ${st.x} ${cy + 2} L ${st.x + 20} ${cy - 8} M ${st.x} ${cy + 2} L ${st.x} ${cy + 22}`, fill: 'none', stroke: '#fff', 'stroke-width': 1.6 }, g);
            } else if (idx === 2) {
                svgEl('rect', { x: st.x - 16, y: cy - 30, width: 32, height: 22, rx: 3, fill: '#eef6fc', stroke: '#234a6b', 'stroke-width': 1.3 }, g);
                svgEl('path', { d: `M ${st.x - 9} ${cy - 19} L ${st.x - 5} ${cy - 15} L ${st.x + 2} ${cy - 23}`, fill: 'none', stroke: '#234a6b', 'stroke-width': 1.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, g);
                svgEl('line', { x1: st.x + 5, y1: cy - 21, x2: st.x + 11, y2: cy - 21, stroke: '#234a6b', 'stroke-width': 1.4 }, g);
                svgEl('line', { x1: st.x + 5, y1: cy - 16, x2: st.x + 11, y2: cy - 16, stroke: '#234a6b', 'stroke-width': 1.4 }, g);
                text(g, st.x, cy + 9, 'Clear cause?', 'chart-label', { 'text-anchor': 'middle', 'font-weight': '600', style: 'fill:#fff;font-size:11px;' });
                text(g, st.x, cy + 25, 'Reproducible?', 'chart-label', { 'text-anchor': 'middle', 'font-weight': '600', style: 'fill:#fff;font-size:11px;' });
            } else if (idx === 3) {
                svgEl('path', { d: `M ${st.x} ${cy - 20} L ${st.x + 17} ${cy - 13} L ${st.x + 17} ${cy + 2} C ${st.x + 17} ${cy + 13} ${st.x + 8} ${cy + 19} ${st.x} ${cy + 22} C ${st.x - 8} ${cy + 19} ${st.x - 17} ${cy + 13} ${st.x - 17} ${cy + 2} L ${st.x - 17} ${cy - 13} Z`, fill: 'none', stroke: '#fff', 'stroke-width': 1.8, 'stroke-linejoin': 'round' }, g);
                svgEl('path', { d: `M ${st.x - 7} ${cy + 1} L ${st.x - 2} ${cy + 7} L ${st.x + 8} ${cy - 5}`, fill: 'none', stroke: '#fff', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, g);
            } else if (idx === 4) {
                svgEl('rect', { x: st.x - 18, y: cy - 20, width: 36, height: 40, rx: 4, fill: 'none', stroke: '#fff', 'stroke-width': 1.8 }, g);
                [-9, 1, 11].forEach(dy => {
                    svgEl('path', { d: `M ${st.x - 11} ${cy + dy} L ${st.x - 8} ${cy + dy + 3} L ${st.x - 4} ${cy + dy - 2}`, fill: 'none', stroke: '#fff', 'stroke-width': 1.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, g);
                    svgEl('line', { x1: st.x, y1: cy + dy, x2: st.x + 11, y2: cy + dy, stroke: '#fff', 'stroke-width': 1.5, 'stroke-linecap': 'round' }, g);
                });
            }

            if (st.sub1) {
                text(g, st.x, cy + 68, st.sub1, 'chart-pie-label', { 'text-anchor': 'middle', style: 'fill:#53616b;font-size:11.5px;' });
            }
            if (st.sub2) {
                text(g, st.x, cy + 86, st.sub2, 'chart-pie-label', {
                    'text-anchor': 'middle',
                    'font-weight': st.boldSub2 ? '700' : '500',
                    style: `fill:${st.boldSub2 ? C.ink : '#53616b'};font-size:11.5px;`
                });
            }

            const onMove = ev => showTip(el, st.tip, ev);
            g.addEventListener('mouseenter', onMove);
            g.addEventListener('mousemove', onMove);
            g.addEventListener('mouseleave', () => hideTip(el));
        });
    }

    /* Fig. 3 — Standardized AutoRLBench task directory structure (paper Fig. 4 style). */
    function renderTaskStructure(el) {
        const W = 1000, H = 342;
        const svg = make(el, W, H, 'Overview of the AutoRLBench task directory structure separating agent-visible files from hidden evaluation artifacts');
        const defs = svgEl('defs', {}, svg);
        const mk = svgEl('marker', { id: 'struct-arrow', viewBox: '0 0 10 10', refX: '8', refY: '5', markerWidth: '5.5', markerHeight: '5.5', orient: 'auto' }, defs);
        svgEl('path', { d: 'M 0 1 L 9 5 L 0 9 z', fill: '#5d6b76' }, mk);

        const drawLock = (parent, x, y) => {
            const g = svgEl('g', {}, parent);
            svgEl('path', { d: `M ${x - 3} ${y} L ${x - 3} ${y - 3.2} A 3 3 0 0 1 ${x + 3} ${y - 3.2} L ${x + 3} ${y}`, fill: 'none', stroke: '#9a4038', 'stroke-width': 1.3 }, g);
            svgEl('rect', { x: x - 4.8, y, width: 9.6, height: 7, rx: 1.5, fill: '#b8463e' }, g);
        };

        const drawPill = (parent, x, y, w, h, label, mode) => {
            const isHidden = mode === 'hidden';
            const isHiddenChip = mode === 'hidden-chip';
            const isNeutral = mode === 'neutral';
            svgEl('rect', {
                x, y, width: w, height: h, rx: 5,
                fill: isHidden ? '#f7e4e2' : isHiddenChip ? '#fff6f5' : isNeutral ? '#ffffff' : '#dde9f4',
                stroke: isHidden ? '#c46b64' : isHiddenChip ? '#d89a94' : isNeutral ? '#8b98a3' : '#4a759c',
                'stroke-width': 1.2,
                'stroke-dasharray': isHidden ? '4 2.5' : ''
            }, parent);
            text(parent, x + (isHidden ? (w - 16) / 2 : w / 2), y + h / 2 + 3.5, label, 'chart-value', {
                'text-anchor': 'middle', 'font-weight': '600',
                style: `fill:${(isHidden || isHiddenChip) ? '#7c2b25' : isNeutral ? C.ink : '#1f3e5c'};font-size:11px;font-family:SFMono-Regular,Consolas,monospace;`
            });
            if (isHidden) drawLock(parent, x + w - 12, y + h / 2 - 2);
        };

        const rootX = 24, rootY = 142, rootW = 248, rootH = 38;
        svgEl('rect', { x: rootX, y: rootY, width: rootW, height: rootH, rx: 8, fill: '#eef1f4', stroke: '#4b5a67', 'stroke-width': 1.5 }, svg);
        text(svg, rootX + rootW / 2, rootY + 23, 'tasks/<category>/<task_id>/', 'chart-value', {
            'text-anchor': 'middle', 'font-weight': '700',
            style: `fill:${C.ink};font-size:11.5px;font-family:SFMono-Regular,Consolas,monospace;`
        });

        svgEl('rect', { x: rootX + 4, y: 200, width: 18, height: 14, rx: 3, fill: '#dde9f4', stroke: '#4a759c', 'stroke-width': 1.2 }, svg);
        text(svg, rootX + 28, 211, 'Agent-Visible', 'chart-label', { 'font-weight': '600', style: 'fill:#2b4761;font-size:12px;' });

        svgEl('rect', { x: rootX + 132, y: 200, width: 18, height: 14, rx: 3, fill: '#f7e4e2', stroke: '#c46b64', 'stroke-width': 1.2, 'stroke-dasharray': '3.5 2' }, svg);
        drawLock(svg, rootX + 162, 206);
        text(svg, rootX + 174, 211, 'Hidden', 'chart-label', { 'font-weight': '600', style: 'fill:#7c2b25;font-size:12px;' });

        const bx = 304, cardX = 330, cardW = 646;
        const targets = [42, 102, 162, 258];
        svgEl('line', { x1: rootX + rootW, y1: rootY + rootH / 2, x2: bx, y2: rootY + rootH / 2, stroke: '#5d6b76', 'stroke-width': 1.5 }, svg);
        svgEl('line', { x1: bx, y1: targets[0], x2: bx, y2: targets[3], stroke: '#5d6b76', 'stroke-width': 1.5 }, svg);
        targets.forEach(ty => {
            svgEl('line', { x1: bx, y1: ty, x2: cardX - 4, y2: ty, stroke: '#5d6b76', 'stroke-width': 1.5, 'marker-end': 'url(#struct-arrow)' }, svg);
        });

        const c1 = svgEl('g', { class: 'chart-cell' }, svg);
        animateMark(c1, 60, 'pop');
        svgEl('rect', { x: cardX, y: 14, width: cardW, height: 54, rx: 9, fill: '#f3f5f7', stroke: '#7d8c97', 'stroke-width': 1.2 }, c1);
        text(c1, cardX + 14, 33, '1. Metadata & Task Card', 'chart-label', { 'font-weight': '700', style: `fill:${C.ink};font-size:13px;` });
        drawPill(c1, cardX + 14, 39, 92, 22, 'README.md', 'neutral');
        drawPill(c1, cardX + 114, 39, 108, 22, 'task.toml', 'hidden');
        text(c1, cardX + cardW - 14, 54, 'Metadata, summary & verification criteria', 'chart-pie-label', { 'text-anchor': 'end', style: 'fill:#53616b;font-size:11.5px;' });

        const c2 = svgEl('g', { class: 'chart-cell' }, svg);
        animateMark(c2, 130, 'pop');
        svgEl('rect', { x: cardX, y: 76, width: cardW, height: 54, rx: 9, fill: '#eaf3ec', stroke: '#6d9b7c', 'stroke-width': 1.2 }, c2);
        text(c2, cardX + 14, 95, '2. Environment (environment/)', 'chart-label', { 'font-weight': '700', style: 'fill:#214a31;font-size:13px;' });
        drawPill(c2, cardX + 14, 101, 114, 22, 'prepare.sh', 'hidden');
        text(c2, cardX + cardW - 14, 116, 'Pinned container image & asset initialization', 'chart-pie-label', { 'text-anchor': 'end', style: 'fill:#3c5b47;font-size:11.5px;' });

        const c3 = svgEl('g', { class: 'chart-cell' }, svg);
        animateMark(c3, 200, 'pop');
        svgEl('rect', { x: cardX, y: 138, width: cardW, height: 54, rx: 9, fill: '#eaf1f8', stroke: '#5a84ab', 'stroke-width': 1.2 }, c3);
        text(c3, cardX + 14, 157, '3. Workspace (workspace/)', 'chart-label', { 'font-weight': '700', style: 'fill:#1e3f5c;font-size:13px;' });
        drawPill(c3, cardX + 14, 163, 132, 22, 'code & scripts/', 'visible');
        drawPill(c3, cardX + 154, 163, 62, 22, 'logs/', 'visible');
        drawPill(c3, cardX + 224, 163, 112, 22, 'metrics.json', 'visible');
        text(c3, cardX + cardW - 14, 178, 'Snapshot of recorded failed run', 'chart-pie-label', { 'text-anchor': 'end', style: 'fill:#38546d;font-size:11.5px;' });

        const c4 = svgEl('g', { class: 'chart-cell' }, svg);
        animateMark(c4, 270, 'pop');
        svgEl('rect', { x: cardX, y: 200, width: cardW, height: 126, rx: 9, fill: '#f3eff7', stroke: '#8c7da3', 'stroke-width': 1.2 }, c4);
        text(c4, cardX + 14, 219, '4. Evaluations (evaluations/)', 'chart-label', { 'font-weight': '700', style: 'fill:#3b2d52;font-size:13px;' });

        const subY = 228, subH = 88, subW = 306;

        svgEl('rect', { x: cardX + 12, y: subY, width: subW, height: subH, rx: 6, fill: 'rgba(255,255,255,0.78)', stroke: '#b9aec9', 'stroke-width': 1 }, c4);
        text(c4, cardX + 22, subY + 17, 'issue/', 'chart-value', { 'font-weight': '700', style: 'fill:#3b2d52;font-size:11.5px;font-family:SFMono-Regular,Consolas,monospace;' });
        drawPill(c4, cardX + 22, subY + 25, 130, 22, 'instruction.md', 'visible');
        svgEl('rect', { x: cardX + 22, y: subY + 53, width: 286, height: 27, rx: 5, fill: '#f7e4e2', stroke: '#c46b64', 'stroke-width': 1.2, 'stroke-dasharray': '4 2.5' }, c4);
        drawPill(c4, cardX + 28, subY + 57, 94, 19, 'oracle.md', 'hidden-chip');
        drawPill(c4, cardX + 130, subY + 57, 94, 19, 'verifier/', 'hidden-chip');
        drawLock(c4, cardX + 294, subY + 65);

        const sub2X = cardX + 328;
        svgEl('rect', { x: sub2X, y: subY, width: subW, height: subH, rx: 6, fill: 'rgba(255,255,255,0.78)', stroke: '#b9aec9', 'stroke-width': 1 }, c4);
        text(c4, sub2X + 10, subY + 17, 'solution/', 'chart-value', { 'font-weight': '700', style: 'fill:#3b2d52;font-size:11.5px;font-family:SFMono-Regular,Consolas,monospace;' });
        drawPill(c4, sub2X + 10, subY + 25, 130, 22, 'instruction.md', 'visible');
        svgEl('rect', { x: sub2X + 10, y: subY + 53, width: 286, height: 27, rx: 5, fill: '#f7e4e2', stroke: '#c46b64', 'stroke-width': 1.2, 'stroke-dasharray': '4 2.5' }, c4);
        drawPill(c4, sub2X + 16, subY + 57, 86, 19, 'oracle/', 'hidden-chip');
        drawPill(c4, sub2X + 110, subY + 57, 94, 19, 'verifier/', 'hidden-chip');
        drawLock(c4, sub2X + 282, subY + 65);
    }

    const renderers = {
        'fig-overview': renderOverview,
        'fig-review-pipeline': renderReviewPipeline,
        'fig-task-structure': renderTaskStructure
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
        } else {
            const io = new IntersectionObserver(
                entries => entries.forEach(e => animateChart(e.target, e.isIntersecting)),
                { threshold: 0.15, rootMargin: '0px 0px -6% 0px' }
            );
            charts.forEach(chart => io.observe(chart));
        }

        const progress = document.querySelector('.blog-progress span');
        const updateProgress = () => {
            const max = document.documentElement.scrollHeight - window.innerHeight;
            if (progress) progress.style.width = `${max > 0 ? (window.scrollY / max) * 100 : 0}%`;
        };
        addEventListener('scroll', updateProgress, { passive: true });
        updateProgress();

        if ('IntersectionObserver' in window) {
            const ci = new IntersectionObserver((entries, observer) => entries.forEach(e => {
                if (!e.isIntersecting) return;
                const target = Number(e.target.dataset.count), start = performance.now();
                const tick = now => {
                    const t = Math.min((now - start) / 720, 1);
                    e.target.textContent = Math.round((1 - Math.pow(1 - t, 3)) * target);
                    if (t < 1) requestAnimationFrame(tick);
                };
                requestAnimationFrame(tick);
                observer.unobserve(e.target);
            }), { threshold: 0.65 });
            document.querySelectorAll('[data-count]').forEach(c => ci.observe(c));

            const toc = [...document.querySelectorAll('.blog-toc a')];
            const headings = toc.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
            const ti = new IntersectionObserver(es => es.forEach(e => {
                if (e.isIntersecting) {
                    toc.forEach(a => a.classList.toggle('is-active', a.getAttribute('href') === `#${e.target.id}`));
                }
            }), { rootMargin: '-18% 0px -68% 0px' });
            headings.forEach(h => ti.observe(h));
        }
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
