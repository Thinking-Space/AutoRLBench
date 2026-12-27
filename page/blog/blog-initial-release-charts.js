/* Figures for "AutoRLBench: Initial Release".
 * Leaderboard and Pareto figures bind directly to window.AUTORLBENCH_RESULTS
 * (results-data.js) and window.AUTORLBENCH_RUNS (trace-data.js) so every number
 * matches the live website leaderboard. */
(() => {
    'use strict';

    const NS = 'http://www.w3.org/2000/svg';
    const REDUCE = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const C = {
        ink: '#243447', muted: '#68727c', grid: '#dce5e8', navy: '#174f86', blue: '#3d82b7',
        paleBlue: '#9ec6dc', red: '#bf2536', warm: '#d86f58', peach: '#f2a07e', sand: '#cfcac0',
        stone: '#e8e4dc', white: '#fbfaf8'
    };

    const MODEL_META = {
        'Claude-Fable-5.2': { agent: 'Claude Code', logo: 'anthropic' },
        'Claude-Opus-5.5': { agent: 'Claude Code', logo: 'anthropic' },
        'Claude-Opus-5.6': { agent: 'Claude Code', logo: 'anthropic' },
        'Claude-Sonnet-5.6': { agent: 'Claude Code', logo: 'anthropic' },
        'GLM-5.3': { agent: 'Claude Code', logo: 'glm' },
        'GLM-5.4': { agent: 'Claude Code', logo: 'glm' },
        'Kimi-K3.1-Pro': { agent: 'Claude Code', logo: 'kimi' },
        'Grok-4.7': { agent: 'Grok Build', logo: 'xai' },
        'Qwen4-Max': { agent: 'Qwen Code', logo: 'qwen' },
        'MiniMax-M4': { agent: 'Minimax Code', logo: 'minimax' },
        'GPT-6.2-Astra': { agent: 'Codex', logo: 'openai' },
        'GPT-6.2-Sol': { agent: 'Codex', logo: 'openai' },
        'GPT-6.3-Astra': { agent: 'Codex', logo: 'openai' },
        'DeepSeek-V4.1-Flash-1017': { agent: 'DeepSeek Harness', logo: 'deepseek' },
        'DeepSeek-V4.1-Flash-1214': { agent: 'DeepSeek Harness', logo: 'deepseek' },
        'HY4': { agent: 'Claude Code', logo: 'hunyuan' },
        'Gemini-4-Neon': { agent: 'Antigravity', logo: 'googlegemini' },
        'Gemini-4-Carbon': { agent: 'Antigravity', logo: 'googlegemini' },
        'Gemini-Helium': { agent: 'Antigravity', logo: 'googlegemini' }
    };

    const MODEL_ORGS = {
        anthropic: { name: 'Anthropic', color: '#BA5B3C' },
        openai: { name: 'OpenAI', color: '#1b1d20' },
        googlegemini: { name: 'Google', color: '#1771E8' },
        kimi: { name: 'Moonshot AI', color: '#002F5B' },
        xai: { name: 'xAI', color: '#636363' },
        glm: { name: 'Zhipu AI', color: '#2b323a' },
        deepseek: { name: 'DeepSeek', color: '#3042D3' },
        qwen: { name: 'Alibaba Qwen', color: '#615CED' },
        minimax: { name: 'MiniMax', color: '#E73562' },
        hunyuan: { name: 'Tencent Hunyuan', color: '#00A3E0' }
    };

    /* Aggregate benchmark composition across all 53 tasks (23 public + 30 held-out)
       and multi-round avg@3 category pass rates across all 51 Issue tasks and
       17 Solution tasks (all recorded rounds averaged per task-model pair). */
    const BENCHMARK_DATA = {
        categoriesCount: [
            ['Algorithm', 20],
            ['Infrastructure', 16],
            ['Configuration', 5],
            ['Environment', 5],
            ['Reward', 5],
            ['Data', 2]
        ],
        domainsCount: [
            ['Math & Logic', 30],
            ['Agentic & Tool Use', 8],
            ['Robotics', 4],
            ['CUA / GUI', 4],
            ['Code & SQL', 4],
            ['Multi-Agent', 2],
            ['Medical QA', 1]
        ],
        contributions: { received: 297, kept: 53 },
        splits: [
            { label: 'Issue (51)', publicCount: 22, heldoutCount: 29 },
            { label: 'Solution (17)', publicCount: 12, heldoutCount: 5 }
        ],
        categoryPassRates: {
            all: [
                ['Configuration', 11.8, null, 5, 0],
                ['Reward', 4.3, 6.9, 4, 2],
                ['Data', 14.9, 0.0, 2, 1],
                ['Environment', 18.4, 17.1, 4, 2],
                ['Algorithm', 11.8, 10.3, 20, 5],
                ['Infrastructure', 11.3, 17.4, 16, 7]
            ],
            'Gemini-4-Neon': [
                ['Configuration', 80.0, null, 5, 0],
                ['Reward', 0.0, 0.0, 4, 2],
                ['Data', 33.3, 0.0, 2, 1],
                ['Environment', 75.0, 75.0, 4, 2],
                ['Algorithm', 58.3, 10.0, 20, 5],
                ['Infrastructure', 70.8, 57.1, 16, 7]
            ],
            'GPT-6.3-Astra': [
                ['Configuration', 13.3, null, 5, 0],
                ['Reward', 0.0, 50.0, 4, 2],
                ['Data', 66.7, 0.0, 2, 1],
                ['Environment', 50.0, 50.0, 4, 2],
                ['Algorithm', 28.3, 30.0, 20, 5],
                ['Infrastructure', 39.6, 28.6, 16, 7]
            ],
            'Gemini-4-Carbon': [
                ['Configuration', 20.0, null, 5, 0],
                ['Reward', 0.0, 0.0, 4, 2],
                ['Data', 33.3, 0.0, 2, 1],
                ['Environment', 33.3, 50.0, 4, 2],
                ['Algorithm', 28.3, 0.0, 20, 5],
                ['Infrastructure', 31.2, 35.7, 16, 7]
            ],
            'Gemini-Helium': [
                ['Configuration', 0.0, null, 5, 0],
                ['Reward', 0.0, 0.0, 4, 2],
                ['Data', 50.0, 0.0, 2, 1],
                ['Environment', 0.0, 0.0, 4, 2],
                ['Algorithm', 22.5, 40.0, 20, 5],
                ['Infrastructure', 18.8, 14.3, 16, 7]
            ],
            'GPT-6.2-Astra': [
                ['Configuration', 33.3, null, 5, 0],
                ['Reward', 50.0, 0.0, 4, 2],
                ['Data', 16.7, 0.0, 2, 1],
                ['Environment', 41.7, 50.0, 4, 2],
                ['Algorithm', 16.7, 10.0, 20, 5],
                ['Infrastructure', 20.8, 14.3, 16, 7]
            ],
            'GPT-6.2-Sol': [
                ['Configuration', 13.3, null, 5, 0],
                ['Reward', 25.0, 50.0, 4, 2],
                ['Data', 16.7, 0.0, 2, 1],
                ['Environment', 25.0, 25.0, 4, 2],
                ['Algorithm', 15.0, 20.0, 20, 5],
                ['Infrastructure', 8.3, 21.4, 16, 7]
            ],
            'DeepSeek-V4.1-Flash-1214': [
                ['Configuration', 0.0, null, 5, 0],
                ['Reward', 0.0, 25.0, 4, 2],
                ['Data', 0.0, 0.0, 2, 1],
                ['Environment', 16.7, 0.0, 4, 2],
                ['Algorithm', 13.3, 0.0, 20, 5],
                ['Infrastructure', 0.0, 35.7, 16, 7]
            ],
            'Claude-Opus-5.6': [
                ['Configuration', 0.0, null, 4, 0],
                ['Reward', 0.0, 0.0, 1, 1],
                ['Data', 0.0, 0.0, 2, 1],
                ['Environment', 25.0, 0.0, 4, 2],
                ['Algorithm', 5.0, 25.0, 20, 4],
                ['Infrastructure', 6.7, 8.3, 15, 6]
            ]
        }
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
    const polar = (cx, cy, radius, angle) => [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
    const sectorPath = (cx, cy, radius, start, end) => {
        const [sx, sy] = polar(cx, cy, radius, start);
        const [ex, ey] = polar(cx, cy, radius, end);
        const large = end - start > Math.PI ? 1 : 0;
        return `M ${cx} ${cy} L ${sx} ${sy} A ${radius} ${radius} 0 ${large} 1 ${ex} ${ey} Z`;
    };
    const pieTextColor = hex => {
        const value = hex.replace('#', '');
        const rgb = [0, 2, 4].map(offset => parseInt(value.slice(offset, offset + 2), 16) / 255);
        const linear = rgb.map(ch => ch <= .04045 ? ch / 12.92 : Math.pow((ch + .055) / 1.055, 2.4));
        return (.2126 * linear[0] + .7152 * linear[1] + .0722 * linear[2]) > .245 ? C.ink : '#fff';
    };

    function getLeaderboardRows() {
        const raw = window.AUTORLBENCH_RESULTS?.leaderboard || [];
        return raw.map((row, index) => {
            const meta = MODEL_META[row.model] || { agent: row.agent || 'Agent', logo: 'openai' };
            return {
                ...meta,
                ...row,
                issue: 100 * row.issue,
                solution: 100 * row.solution,
                overall: 100 * row.overall,
                issue_se: 100 * (row.issue_se || 0),
                solution_se: 100 * (row.solution_se || 0),
                overall_se: 100 * (row.overall_se || 0),
                passed: (row.issue_pass || 0) + (row.solution_pass || 0),
                total: (row.issue_tasks || 0) + (row.solution_tasks || 0),
                index
            };
        });
    }

    function getTrajectoryTimes() {
        const runs = (window.AUTORLBENCH_RUNS || []).concat(window.AUTORLBENCH_RETRY_RUNS || []);
        const acc = {};
        runs.forEach(run => {
            if (!run.model || !(run.durationMs > 0)) return;
            const entry = acc[run.model] || (acc[run.model] = { total: 0, count: 0 });
            entry.total += run.durationMs;
            entry.count += 1;
        });
        const out = {};
        Object.entries(acc).forEach(([model, entry]) => {
            out[model] = { minutes: entry.total / entry.count / 60000, samples: entry.count };
        });
        return out;
    }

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

    /* Keep the top institution list synced with team-data.js. */
    function syncInstitutionsList() {
        const list = document.getElementById('release-institutions-list');
        if (!list || typeof INSTITUTIONS === 'undefined' || !INSTITUTIONS.length) return;
        const logos = typeof INSTITUTION_LOGOS !== 'undefined' ? INSTITUTION_LOGOS : {};
        list.textContent = '';
        INSTITUTIONS.forEach(name => {
            const li = document.createElement('li');
            li.className = 'release-inst-item';
            if (Object.prototype.hasOwnProperty.call(logos, name)) {
                const logo = document.createElement('span');
                logo.className = 'release-inst-logo';
                logo.style.setProperty('--cell', String(logos[name]));
                logo.setAttribute('aria-hidden', 'true');
                li.appendChild(logo);
            }
            const span = document.createElement('span');
            span.textContent = name;
            li.appendChild(span);
            list.appendChild(li);
        });
    }

    /* Keep the HTML leaderboard table synced with results-data.js. */
    function syncLeaderboardTable() {
        const tbody = document.getElementById('release-leaderboard-body');
        const rows = getLeaderboardRows()
            .sort((a, b) => Number(b.overall.toFixed(1)) - Number(a.overall.toFixed(1)) || a.index - b.index);
        if (!tbody || !rows.length) return;
        const fmt = (val, se) => se > 0
            ? `${val.toFixed(1)}%<span class="release-table-se">±${se.toFixed(1)}</span>`
            : `${val.toFixed(1)}%`;
        let prevKey = null, rank = 0;
        const html = rows.map((row, idx) => {
            const key = row.overall.toFixed(1);
            if (key !== prevKey) { rank = idx + 1; prevKey = key; }
            return `<tr>`
                + `<td>${rank}</td>`
                + `<td><span class="release-table-model"><img src="../images/logos/${row.logo}.png" alt="" loading="lazy">${row.model}</span></td>`
                + `<td>${row.agent}</td>`
                + `<td class="release-table-num">${fmt(row.issue, row.issue_se)}</td>`
                + `<td class="release-table-num">${row.solution_tasks ? fmt(row.solution, row.solution_se) : '—'}</td>`
                + `<td class="release-table-num release-table-overall">${fmt(row.overall, row.overall_se)}</td>`
                + `</tr>`;
        });
        tbody.innerHTML = html.join('');
    }

    /* Fig. 1 — Interactive 19-model leaderboard chart (Overall / Issue / Solution). */
    function renderLeaderboard(el) {
        const allRows = getLeaderboardRows();
        if (!allRows.length) return;
        const modes = [
            { key: 'overall', label: 'Overall', field: 'overall', seField: 'overall_se', max: 60, subtitle: 'Overall avg@3 = (Issue + Solution) / 2' },
            { key: 'issue', label: 'Issue (51)', field: 'issue', seField: 'issue_se', max: 70, subtitle: 'Issue avg@3 across 51 tasks' },
            { key: 'solution', label: 'Solution (17)', field: 'solution', seField: 'solution_se', max: 50, subtitle: 'Solution avg@3 across 17 tasks' }
        ];
        let active = 'overall';

        let bar = el.querySelector('.release-chart-tabs');
        if (!bar) {
            bar = document.createElement('div');
            bar.className = 'release-chart-tabs';
            el.prepend(bar);
        }
        bar.textContent = '';
        const group = document.createElement('div');
        group.className = 'release-tab-group';
        const meta = document.createElement('span');
        meta.className = 'release-tab-meta';
        bar.append(group, meta);

        const buttons = {};
        modes.forEach(m => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'release-tab' + (m.key === active ? ' is-active' : '');
            btn.textContent = m.label;
            btn.addEventListener('click', () => {
                if (active === m.key) return;
                active = m.key;
                Object.entries(buttons).forEach(([k, b]) => b.classList.toggle('is-active', k === active));
                draw(true);
            });
            buttons[m.key] = btn;
            group.appendChild(btn);
        });

        function draw(reanimate) {
            hideTip(el);
            const mode = modes.find(m => m.key === active);
            meta.textContent = mode.subtitle;
            const rows = allRows.slice().sort((a, b) =>
                Number(b[mode.field].toFixed(1)) - Number(a[mode.field].toFixed(1)) || a.index - b.index
            );

            const W = 1000, H = 472;
            const x0 = 64, x1 = 982, plotTop = 44, yBase = 308;
            const plotW = x1 - x0, plotH = yBase - plotTop;
            const y = val => yBase - (Math.min(val, mode.max) / mode.max) * plotH;
            const step = plotW / rows.length;
            const barW = Math.min(step * 0.58, 36);

            const svg = make(el, W, H, `AutoRLBench leaderboard (${mode.label})`);
            const ticks = mode.max === 70 ? [0, 10, 20, 30, 40, 50, 60, 70]
                : mode.max === 50 ? [0, 10, 20, 30, 40, 50]
                : [0, 10, 20, 30, 40, 50, 60];
            ticks.forEach(t => {
                svgEl('line', { x1: x0, y1: y(t), x2: x1, y2: y(t), class: 'chart-grid' }, svg);
                text(svg, x0 - 10, y(t) + 4, `${t}%`, 'chart-axis', { 'text-anchor': 'end' });
            });
            svgEl('line', { x1: x0, y1: yBase, x2: x1, y2: yBase, class: 'chart-axis-line' }, svg);

            const mean = rows.reduce((s, r) => s + r[mode.field], 0) / rows.length;
            const meanLine = svgEl('line', {
                x1: x0, y1: y(mean), x2: x1, y2: y(mean),
                stroke: '#9aa7b0', 'stroke-width': 1.15, 'stroke-dasharray': '4 4'
            }, svg);
            animateMark(meanLine, 260, 'pop');

            rows.forEach((row, i) => {
                const org = MODEL_ORGS[row.logo] || { name: 'Other', color: C.navy };
                const cx = x0 + step * (i + 0.5);
                const bx = cx - barW / 2;
                const val = row[mode.field];
                const se = row[mode.seField] || 0;
                const by = y(val);
                const bh = Math.max(yBase - by, 0.8);
                const delay = 50 + i * 35;

                const r = Math.min(3.5, barW / 2, bh / 2);
                const pathD = bh > 2
                    ? `M ${bx} ${yBase} L ${bx} ${by + r} Q ${bx} ${by} ${bx + r} ${by} L ${bx + barW - r} ${by} Q ${bx + barW} ${by} ${bx + barW} ${by + r} L ${bx + barW} ${yBase} Z`
                    : `M ${bx} ${yBase} L ${bx} ${yBase - 1.5} L ${bx + barW} ${yBase - 1.5} L ${bx + barW} ${yBase} Z`;
                const barNode = svgEl('path', { d: pathD, fill: org.color, class: 'chart-bar' }, svg);
                animateMark(barNode, delay, 'rise');

                const yHi = y(Math.min(val + se, mode.max));
                const yLo = Math.min(y(Math.max(val - se, 0)), yBase);
                if (se > 0) {
                    const cap = Math.min(5, barW * 0.28);
                    const gErr = svgEl('g', { class: 'chart-pop' }, svg);
                    animateMark(gErr, delay + 180, 'pop');
                    svgEl('line', { x1: cx - cap, y1: yLo, x2: cx + cap, y2: yLo, stroke: '#fff', 'stroke-width': 4, 'stroke-linecap': 'round' }, gErr);
                    svgEl('line', { x1: cx, y1: yHi, x2: cx, y2: yLo, stroke: C.ink, 'stroke-width': 1.6 }, gErr);
                    svgEl('line', { x1: cx - cap, y1: yHi, x2: cx + cap, y2: yHi, stroke: C.ink, 'stroke-width': 1.6 }, gErr);
                    svgEl('line', { x1: cx - cap, y1: yLo, x2: cx + cap, y2: yLo, stroke: C.ink, 'stroke-width': 1.6 }, gErr);
                }

                const valText = text(svg, cx, yHi - 8, val.toFixed(1), 'chart-value', {
                    'text-anchor': 'middle', 'font-size': '11.5px',
                    style: 'paint-order: stroke; stroke: #fbfaf8; stroke-width: 4px; stroke-linejoin: round;'
                });
                animateMark(valText, delay + 150, 'pop');

                const logo = svgEl('image', {
                    x: cx - 9, y: yBase + 10, width: 18, height: 18,
                    href: `../images/logos/${row.logo}.png`, preserveAspectRatio: 'xMidYMid meet',
                    class: 'chart-pop'
                }, svg);
                animateMark(logo, delay + 60, 'pop');

                const ay = yBase + 42;
                const label = svgEl('text', {
                    x: cx, y: ay, class: 'chart-x-label', 'text-anchor': 'end',
                    transform: `rotate(-45 ${cx} ${ay})`, 'font-size': '11.5px'
                }, svg);
                const t1 = document.createElementNS(NS, 'tspan');
                t1.setAttribute('x', cx);
                t1.textContent = row.model;
                const t2 = document.createElementNS(NS, 'tspan');
                t2.setAttribute('x', cx);
                t2.setAttribute('dy', '12.5');
                t2.setAttribute('fill', '#68727c');
                t2.setAttribute('font-size', '10px');
                t2.textContent = `(${row.agent})`;
                label.append(t1, t2);

                const hit = svgEl('rect', {
                    x: x0 + step * i, y: plotTop, width: step, height: plotH,
                    fill: 'transparent', style: 'cursor: default;'
                }, svg);
                const withSe = (v, s) => s > 0 ? `${v.toFixed(1)}% ± ${s.toFixed(1)}` : `${v.toFixed(1)}%`;
                const onMove = ev => showTip(el, [
                    row.model,
                    `${org.name} · ${row.agent}`,
                    `Overall ${withSe(row.overall, row.overall_se)} · pass@3 ${row.passed}/${row.total}`,
                    `Issue ${withSe(row.issue, row.issue_se)} · Solution ${withSe(row.solution, row.solution_se)}`
                ], ev);
                hit.addEventListener('mouseenter', onMove);
                hit.addEventListener('mousemove', onMove);
                hit.addEventListener('mouseleave', () => hideTip(el));
            });

            text(svg, x1 - 4, y(mean) - 7, `mean ${mean.toFixed(1)}%`, 'chart-axis', {
                'text-anchor': 'end',
                style: 'paint-order: stroke; stroke: #fbfaf8; stroke-width: 4px; stroke-linejoin: round;'
            });

            if (reanimate && !REDUCE && el.classList.contains('is-visible')) {
                el.classList.add('is-reset');
                el.classList.remove('is-visible');
                void el.offsetWidth;
                el.classList.remove('is-reset');
                requestAnimationFrame(() => el.classList.add('is-visible'));
            }
        }
        draw(false);
    }

    /* Fig. 2 — Benchmark composition: Categories (pie), Domains (pie), Curation (297->53) & side-by-side Issue/Solution splits. */
    function renderComposition(el) {
        const svg = make(el, 1000, 412, 'AutoRLBench task composition: categories, domains, 297 contributions curated to 53 tasks, and side-by-side Issue and Solution public vs. held-out splits');
        const catColors = ['#104680', '#317CB7', '#6DADD1', '#F6B293', '#DC6D57', '#6D011F'];
        const domColors = ['#104680', '#317CB7', '#6DADD1', '#B6D7E8', '#F6B293', '#DC6D57', '#6D011F'];

        const drawPiePanel = (title, items, colors, cx, cy, r, legendX, legendY, cols, idx) => {
            text(svg, cx, 28, title, 'chart-title', { 'text-anchor': 'middle', 'font-size': '19px' });
            const total = items.reduce((s, it) => s + it[1], 0);
            let angle = -Math.PI / 2;
            items.forEach(([label, count], i) => {
                const end = angle + (count / total) * Math.PI * 2;
                const col = colors[i % colors.length];
                const wedge = svgEl('path', {
                    d: sectorPath(cx, cy, r, angle, end), fill: col,
                    stroke: C.white, 'stroke-width': 2, class: 'chart-wedge'
                }, svg);
                wedge.style.setProperty('--delay', `${idx * 150 + i * 50}ms`);
                const share = count / total;
                if (share >= 0.085) {
                    const mid = (angle + end) / 2;
                    const [tx, ty] = polar(cx, cy, r * 0.58, mid);
                    const vl = text(svg, tx, ty, `${(share * 100).toFixed(0)}%`, 'chart-pie-value');
                    vl.style.fill = pieTextColor(col);
                }
                const colIdx = i % cols;
                const rowIdx = Math.floor(i / cols);
                const lx = legendX + colIdx * (cols === 2 ? 140 : 160);
                const ly = legendY + rowIdx * 18;
                svgEl('rect', { x: lx, y: ly - 8, width: 9, height: 9, rx: 1.5, fill: col }, svg);
                text(svg, lx + 14, ly, `${label} (${count})`, 'chart-pie-label');
                angle = end;
            });
        };

        drawPiePanel('(a) Failure Categories (53)', BENCHMARK_DATA.categoriesCount, catColors, 160, 152, 90, 28, 288, 2, 0);
        drawPiePanel('(b) Application Domains (53)', BENCHMARK_DATA.domainsCount, domColors, 486, 152, 90, 348, 288, 2, 1);

        // (c) Curation (297 -> 53) + Side-by-side Issue & Solution public vs. held-out bars
        const sx = 674, sw = 304;
        text(svg, sx + sw / 2, 28, '(c) Curation & Splits', 'chart-title', { 'text-anchor': 'middle', 'font-size': '19px' });

        // Top block: 297 contributions received -> 53 kept
        const { received, kept } = BENCHMARK_DATA.contributions;
        const pctKept = ((kept / received) * 100).toFixed(1);
        text(svg, sx, 62, 'Community contributions', 'chart-label', { 'font-weight': '600', fill: C.ink, 'font-size': '12.5px' });
        const fullBarW = 248;
        const keptBarW = Math.max((kept / received) * fullBarW, 24);

        const recBar = svgEl('rect', { x: sx, y: 74, width: fullBarW, height: 22, rx: 3, fill: '#ddd8ce', class: 'chart-hbar' }, svg);
        animateMark(recBar, 320, 'hbar');
        text(svg, sx + 8, 89, 'Received', 'chart-pie-label', { fill: '#3f4b56', 'font-weight': '600', 'font-size': '11px' });
        text(svg, sx + fullBarW + 8, 89, String(received), 'chart-value', { 'font-weight': '700', 'font-size': '12.5px' });

        const keptBar = svgEl('rect', { x: sx, y: 103, width: keptBarW, height: 22, rx: 3, fill: C.ink, class: 'chart-hbar' }, svg);
        animateMark(keptBar, 400, 'hbar');
        text(svg, sx + keptBarW + 8, 118, `${kept} kept (${pctKept}%)`, 'chart-value', { 'font-weight': '700', 'font-size': '12.5px' });

        svgEl('line', { x1: sx, y1: 142, x2: sx + sw, y2: 142, stroke: C.grid, 'stroke-width': 1 }, svg);

        // Bottom block: Issue (51) and Solution (17) Public vs. Held-out side-by-side
        text(svg, sx, 164, 'Public vs. Held-out by track', 'chart-label', { 'font-weight': '600', fill: C.ink, 'font-size': '12.5px' });
        const gx0 = sx + 28, gx1 = sx + sw - 4, yTop = 192, yBase = 304, gh = yBase - yTop, maxY = 32;
        [0, 10, 20, 30].forEach(t => {
            const yy = yBase - (t / maxY) * gh;
            svgEl('line', { x1: gx0, y1: yy, x2: gx1, y2: yy, class: 'chart-grid' }, svg);
            text(svg, gx0 - 6, yy + 3.5, String(t), 'chart-axis', { 'text-anchor': 'end', 'font-size': '10.5px' });
        });
        svgEl('line', { x1: gx0, y1: yBase, x2: gx1, y2: yBase, class: 'chart-axis-line' }, svg);

        const groupCenters = [gx0 + (gx1 - gx0) * 0.27, gx0 + (gx1 - gx0) * 0.74];
        const barW = 34, barGap = 8;
        BENCHMARK_DATA.splits.forEach((row, i) => {
            const cx = groupCenters[i];
            const vals = [
                { count: row.publicCount, color: C.navy },
                { count: row.heldoutCount, color: C.peach }
            ];
            vals.forEach((v, j) => {
                const bx = j === 0 ? cx - barGap / 2 - barW : cx + barGap / 2;
                const bh = Math.max((v.count / maxY) * gh, 4);
                const by = yBase - bh;
                const bar = svgEl('rect', { x: bx, y: by, width: barW, height: bh, rx: 3, fill: v.color, class: 'chart-bar' }, svg);
                animateMark(bar, 480 + i * 110 + j * 55, 'rise');
                const valTxt = text(svg, bx + barW / 2, by - 6, String(v.count), 'chart-value', { 'text-anchor': 'middle', 'font-weight': '700', 'font-size': '12px' });
                animateMark(valTxt, 560 + i * 110 + j * 55, 'pop');
            });
            text(svg, cx, yBase + 22, row.label, 'chart-x-label', { 'text-anchor': 'middle', 'font-weight': '600', 'font-size': '12px' });
        });

        svgEl('rect', { x: sx, y: 350, width: 10, height: 10, rx: 2, fill: C.navy }, svg);
        text(svg, sx + 15, 359, 'Public (23 total)', 'chart-pie-label', { 'font-size': '11px' });
        svgEl('rect', { x: sx + 132, y: 350, width: 10, height: 10, rx: 2, fill: C.peach }, svg);
        text(svg, sx + 147, 359, 'Held-out (30 total)', 'chart-pie-label', { 'font-size': '11px' });
    }

    /* Fig. 3 — Three-stage containerized evaluation pipeline (Prepare -> Execution -> Verifier). */
    function renderPipeline(el) {
        const svg = make(el, 1000, 368, 'AutoRLBench three-stage containerized pipeline: Prepare, Execution, and Verifier');
        const defs = svgEl('defs', {}, svg);
        const mk = svgEl('marker', { id: 'pipe-arrow', viewBox: '0 0 10 10', refX: '8.5', refY: '5', markerWidth: '6.5', markerHeight: '6.5', orient: 'auto' }, defs);
        svgEl('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: '#6b7a86' }, mk);

        const boxes = [
            {
                x: 24, y: 32, w: 205, h: 278, tag: 'STAGE 01 · NETWORKED', title: 'Prepare',
                fill: '#eef4f8', stroke: '#3d82b7', accent: '#174f86',
                lines: ['8 fixed shared container', 'images (digest-pinned)', '', 'Fetches base models,', 'datasets & dependencies']
            },
            {
                x: 274, y: 32, w: 266, h: 278, tag: 'STAGE 02 · OFFLINE', title: 'Agent Execution',
                fill: '#fdf7f4', stroke: '#d86f58', accent: '#9a4038',
                lines: ['Agent-visible only:', '• instruction.md', '• workspace/ (code, configs,', '  logs, curves, metrics)', '', 'No network · No oracles', 'No agent-run training']
            },
            {
                x: 586, y: 32, w: 390, h: 130, tag: 'STAGE 03A · ISSUE VERIFIER', title: 'Issue Judge',
                fill: '#f4f7f9', stroke: '#243447', accent: '#243447',
                lines: ['3-vote structured check: verdict + required entities +', 'underlying mechanisms (no GPU rerun needed).']
            },
            {
                x: 586, y: 180, w: 390, h: 130, tag: 'STAGE 03B · SOLUTION VERIFIER', title: 'Clean Rerun & Metric Grading',
                fill: '#f9f3f3', stroke: '#9a4038', accent: '#9a4038',
                lines: ['Relaunches full RL training and grades validation & training', 'metrics against thresholds calibrated on the reference fix.']
            }
        ];

        boxes.forEach((b, i) => {
            const g = svgEl('g', { class: 'chart-cell' }, svg);
            animateMark(g, i * 110, 'pop');
            svgEl('rect', { x: b.x, y: b.y, width: b.w, height: b.h, rx: 14, fill: b.fill, stroke: b.stroke, 'stroke-width': 1.5 }, g);
            text(g, b.x + 18, b.y + 26, b.tag, 'chart-hacking-step', { fill: b.accent, 'font-size': '10.5px' });
            text(g, b.x + 18, b.y + 52, b.title, 'chart-hacking-title', { 'font-size': '18px' });
            b.lines.forEach((ln, j) => {
                if (!ln) return;
                text(g, b.x + 18, b.y + 76 + j * 18, ln, 'chart-label', { 'font-size': '12.5px', fill: '#3f4d57' });
            });
        });

        // Connecting arrows
        const a1 = svgEl('path', { d: 'M 229 171 L 270 171', stroke: '#6b7a86', 'stroke-width': 2, fill: 'none', 'marker-end': 'url(#pipe-arrow)' }, svg);
        animatePath(a1, 140);
        const a2 = svgEl('path', { d: 'M 540 128 L 582 97', stroke: '#6b7a86', 'stroke-width': 2, fill: 'none', 'marker-end': 'url(#pipe-arrow)' }, svg);
        animatePath(a2, 260);
        const a3 = svgEl('path', { d: 'M 540 214 L 582 245', stroke: '#6b7a86', 'stroke-width': 2, fill: 'none', 'marker-end': 'url(#pipe-arrow)' }, svg);
        animatePath(a3, 320);
    }

    /* Fig. 4 — Per-category Issue vs. Solution pass rates with model selector. */
    function renderCategoryBars(el, selected = 'all') {
        const options = [
            ['all', 'All 19 Models (avg)'],
            ['Gemini-4-Neon', 'Gemini-4-Neon'],
            ['GPT-6.3-Astra', 'GPT-6.3-Astra'],
            ['Gemini-4-Carbon', 'Gemini-4-Carbon'],
            ['Gemini-Helium', 'Gemini-Helium'],
            ['GPT-6.2-Astra', 'GPT-6.2-Astra'],
            ['GPT-6.2-Sol', 'GPT-6.2-Sol'],
            ['DeepSeek-V4.1-Flash-1214', 'DeepSeek-V4.1-Flash-1214'],
            ['Claude-Opus-5.6', 'Claude-Opus-5.6']
        ];

        let controls = el.querySelector('.chart-controls');
        if (!controls) {
            controls = document.createElement('div');
            controls.className = 'chart-controls';
            const lbl = document.createElement('span');
            lbl.className = 'chart-control-label';
            lbl.textContent = 'Model:';
            const sel = document.createElement('select');
            sel.className = 'chart-select';
            sel.setAttribute('aria-label', 'Select model for category pass rates');
            options.forEach(([v, n]) => {
                const opt = document.createElement('option');
                opt.value = v;
                opt.textContent = n;
                sel.appendChild(opt);
            });
            sel.onchange = () => {
                renderCategoryBars(el, sel.value);
                if (!REDUCE && el.classList.contains('is-visible')) {
                    el.classList.add('is-reset');
                    el.classList.remove('is-visible');
                    void el.offsetWidth;
                    el.classList.remove('is-reset');
                    requestAnimationFrame(() => el.classList.add('is-visible'));
                }
            };
            controls.append(lbl, sel);
            el.prepend(controls);
        }
        controls.querySelector('select').value = selected;

        const rows = BENCHMARK_DATA.categoryPassRates[selected] || BENCHMARK_DATA.categoryPassRates.all;
        const title = selected === 'all' ? 'Pass rate by failure category · 19-Model Average' : `Pass rate by failure category · ${selected}`;
        const svg = make(el, 960, 420, title);
        addTitle(svg, title, 56, 30);

        // Legend at top right
        svgEl('rect', { x: 726, y: 18, width: 12, height: 12, rx: 2, fill: C.navy }, svg);
        text(svg, 744, 28, 'Issue', 'chart-legend-text');
        svgEl('rect', { x: 816, y: 18, width: 12, height: 12, rx: 2, fill: C.red }, svg);
        text(svg, 834, 28, 'Solution', 'chart-legend-text');

        const x = 58, y = 62, w = 860, h = 266, max = 100;
        [0, 25, 50, 75, 100].forEach(tick => {
            const yy = y + h - (tick / max) * h;
            svgEl('line', { x1: x, y1: yy, x2: x + w, y2: yy, class: 'chart-grid' }, svg);
            text(svg, x - 10, yy + 4, `${tick}%`, 'chart-axis', { 'text-anchor': 'end' });
        });
        svgEl('line', { x1: x, y1: y + h, x2: x + w, y2: y + h, class: 'chart-axis-line' }, svg);

        const step = w / rows.length, groupW = step * 0.68, bw = groupW * 0.4, gap = groupW * 0.14;
        rows.forEach(([cat, diag, rep, issueN, solN], i) => {
            const cx = x + i * step + step / 2;
            [diag, rep].forEach((val, j) => {
                const bx = cx - groupW / 2 + j * (bw + gap);
                if (val === null) {
                    text(svg, bx + bw / 2, y + h - 10, '—', 'chart-axis', { 'text-anchor': 'middle', fill: '#98a3ab' });
                    return;
                }
                const bh = val > 0 ? Math.max((val / max) * h, 4) : 2;
                const by = y + h - bh;
                const bar = svgEl('rect', {
                    x: bx, y: by, width: bw, height: bh, rx: 2.5,
                    fill: j ? C.red : C.navy, opacity: val > 0 ? 1 : 0.25, class: 'chart-bar'
                }, svg);
                animateMark(bar, i * 80 + j * 60, 'rise');
                text(svg, bx + bw / 2, by - 8, `${val.toFixed(1)}%`, 'chart-value', { 'text-anchor': 'middle', 'font-size': '12.5px' });
            });
            text(svg, cx, y + h + 28, cat, 'chart-x-label', { 'text-anchor': 'middle', 'font-weight': '600' });
            text(svg, cx, y + h + 47, `${issueN} Issue · ${solN} Sol`, 'chart-axis', { 'text-anchor': 'middle', 'font-size': '11.5px', fill: C.muted });
        });
    }

    /* Fig. 5 — Pareto Frontier (Pass Rate vs. Average Wall-Clock Time, log scale). */
    function renderPareto(el) {
        const allRows = getLeaderboardRows();
        const times = getTrajectoryTimes();
        if (!allRows.length) return;

        const modes = [
            { key: 'overall', label: 'Overall Pass', field: 'overall', axis: 'overall pass rate' },
            { key: 'issue', label: 'Issue Pass', field: 'issue', axis: 'issue pass rate' },
            { key: 'solution', label: 'Solution Pass', field: 'solution', axis: 'solution pass rate' }
        ];
        let active = 'overall';

        let bar = el.querySelector('.release-chart-tabs');
        if (!bar) {
            bar = document.createElement('div');
            bar.className = 'release-chart-tabs';
            el.prepend(bar);
        }
        bar.textContent = '';
        const group = document.createElement('div');
        group.className = 'release-tab-group';
        const countEl = document.createElement('span');
        countEl.className = 'release-tab-meta';
        bar.append(group, countEl);

        const buttons = {};
        modes.forEach(m => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'release-tab' + (m.key === active ? ' is-active' : '');
            btn.textContent = m.label;
            btn.addEventListener('click', () => {
                if (active === m.key) return;
                active = m.key;
                Object.entries(buttons).forEach(([k, b]) => b.classList.toggle('is-active', k === active));
                draw(true);
            });
            buttons[m.key] = btn;
            group.appendChild(btn);
        });

        function draw(reanimate) {
            hideTip(el);
            const mode = modes.find(m => m.key === active);
            const points = allRows
                .map(row => times[row.model] ? { row, value: row[mode.field], time: times[row.model] } : null)
                .filter(Boolean);
            countEl.textContent = `Models with trace timings (${points.length}/${allRows.length})`;

            const W = 1000, H = 550;
            const plotLeft = 68, plotRight = 972, plotTop = 28, plotBottom = 456;
            const plotW = plotRight - plotLeft, plotH = plotBottom - plotTop;
            const maxScore = mode.key === 'issue' ? 70 : mode.key === 'solution' ? 50 : 60;
            const xTicks = [
                { time: 160, x: plotLeft },
                { time: 80, x: plotLeft + plotW * 0.24 },
                { time: 40, x: plotLeft + plotW * 0.48 },
                { time: 20, x: plotLeft + plotW * 0.74 },
                { time: 8, x: plotRight }
            ];
            const xTime = minutes => {
                const t = Math.min(Math.max(minutes, 8), 160);
                for (let i = 0; i < xTicks.length - 1; i++) {
                    const l = xTicks[i], r = xTicks[i + 1];
                    if (t <= l.time && t >= r.time) {
                        const frac = (Math.log(l.time) - Math.log(t)) / (Math.log(l.time) - Math.log(r.time));
                        return l.x + frac * (r.x - l.x);
                    }
                }
                return t >= 160 ? xTicks[0].x : xTicks[xTicks.length - 1].x;
            };
            const yScore = val => plotBottom - (Math.max(0, Math.min(val, maxScore)) / maxScore) * plotH;

            const svg = make(el, W, H, `Pareto frontier: ${mode.axis} vs. average agent wall-clock time`);
            for (let t = 0; t <= maxScore; t += 10) {
                svgEl('line', { x1: plotLeft, y1: yScore(t), x2: plotRight, y2: yScore(t), class: 'chart-grid' }, svg);
                text(svg, plotLeft - 10, yScore(t) + 4, `${t}%`, 'chart-axis', { 'text-anchor': 'end' });
            }
            xTicks.forEach(tick => {
                svgEl('line', { x1: tick.x, y1: plotTop, x2: tick.x, y2: plotBottom, stroke: '#e8eff2', 'stroke-width': 1, 'stroke-dasharray': '3 5' }, svg);
                svgEl('line', { x1: tick.x, y1: plotBottom, x2: tick.x, y2: plotBottom + 5, class: 'chart-axis-line' }, svg);
                text(svg, tick.x, plotBottom + 24, `${tick.time} min`, 'chart-axis', { 'text-anchor': 'middle' });
            });
            svgEl('line', { x1: plotLeft, y1: plotTop, x2: plotLeft, y2: plotBottom, class: 'chart-axis-line' }, svg);
            svgEl('line', { x1: plotLeft, y1: plotBottom, x2: plotRight, y2: plotBottom, class: 'chart-axis-line' }, svg);

            const yTitle = text(svg, 18, plotTop + plotH / 2, mode.axis, 'chart-axis', { 'text-anchor': 'middle', 'font-weight': '600' });
            yTitle.setAttribute('transform', `rotate(-90 18 ${plotTop + plotH / 2})`);
            text(svg, (plotLeft + plotRight) / 2, plotBottom + 58, 'avg agent wall-clock per rollout (log scale · faster →)', 'chart-axis', { 'text-anchor': 'middle', 'font-weight': '600' });

            const mean = points.reduce((s, p) => s + p.value, 0) / points.length;
            const meanY = yScore(mean);
            svgEl('line', { x1: plotLeft, y1: meanY, x2: plotRight, y2: meanY, stroke: '#9aa5aa', 'stroke-width': 1.1, 'stroke-dasharray': '4 4' }, svg);

            const frontier = points.filter(p => !points.some(o => o !== p
                && o.time.minutes <= p.time.minutes && o.value >= p.value
                && (o.time.minutes < p.time.minutes || o.value > p.value)))
                .sort((a, b) => b.time.minutes - a.time.minutes);
            const frontierPts = frontier.map(p => ({ x: xTime(p.time.minutes), y: yScore(p.value) }));
            if (frontierPts.length >= 2) {
                const d = frontierPts.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
                const fPath = svgEl('path', { d, stroke: '#9a4038', 'stroke-width': 2.2, 'stroke-dasharray': '6 5', fill: 'none', class: 'chart-pop' }, svg);
                animateMark(fPath, 240, 'pop');
            }

            // Nudge overlapping badges apart
            const coords = points.map(p => ({ ...p, x: xTime(p.time.minutes), y: yScore(p.value) }));
            const badgeR = 13, badgeSize = 28;
            for (let round = 0; round < 32; round++) {
                let moved = false;
                for (let a = 0; a < coords.length; a++) {
                    for (let b = a + 1; b < coords.length; b++) {
                        const p = coords[a], q = coords[b];
                        const dx = q.x - p.x, dy = q.y - p.y;
                        if (Math.abs(dx) >= badgeSize || Math.abs(dy) >= badgeSize) continue;
                        const gx = (badgeSize - Math.abs(dx)) / 2, gy = (badgeSize - Math.abs(dy)) / 2;
                        if (gx <= gy) { const s = dx >= 0 ? 1 : -1; p.x -= s * gx; q.x += s * gx; }
                        else { const s = dy >= 0 ? 1 : -1; p.y -= s * gy; q.y += s * gy; }
                        moved = true;
                    }
                }
                coords.forEach(p => {
                    p.x = Math.max(plotLeft + badgeR + 2, Math.min(plotRight - badgeR - 2, p.x));
                    p.y = Math.max(plotTop + badgeR + 2, Math.min(plotBottom - badgeR - 2, p.y));
                });
                if (!moved) break;
            }

            // Collision-aware placement for the mean label so it never touches any model badge
            const logoBoxes = coords.map(p => ({ x: p.x - badgeR - 3, y: p.y - badgeR - 3, w: badgeR * 2 + 6, h: badgeR * 2 + 6 }));
            const hit = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
            const inside = box => box.x >= plotLeft + 2 && box.x + box.w <= plotRight - 2 && box.y >= plotTop + 2 && box.y + box.h <= plotBottom - 2;
            const meanStr = `mean ${mean.toFixed(1)}%`;
            const meanW = 84, meanH = 16;
            const meanCands = [
                { x: plotRight - 6, y: meanY - 7, anchor: 'end', box: { x: plotRight - 6 - meanW, y: meanY - 19, w: meanW, h: meanH } },
                { x: plotLeft + 6, y: meanY - 7, anchor: 'start', box: { x: plotLeft + 6, y: meanY - 19, w: meanW, h: meanH } },
                { x: plotRight - 6, y: meanY + 15, anchor: 'end', box: { x: plotRight - 6 - meanW, y: meanY + 3, w: meanW, h: meanH } },
                { x: plotLeft + 6, y: meanY + 15, anchor: 'start', box: { x: plotLeft + 6, y: meanY + 3, w: meanW, h: meanH } },
                { x: (plotLeft + plotRight) / 2, y: meanY - 7, anchor: 'middle', box: { x: (plotLeft + plotRight) / 2 - meanW / 2, y: meanY - 19, w: meanW, h: meanH } }
            ];
            const minClearance = box => Math.min(...coords.map(p => {
                const dx = Math.max(box.x - p.x, 0, p.x - (box.x + box.w));
                const dy = Math.max(box.y - p.y, 0, p.y - (box.y + box.h));
                return Math.hypot(dx, dy);
            }));
            const bestMean = meanCands.slice().sort((a, b) => {
                const aHit = logoBoxes.filter(lb => hit(a.box, lb)).length;
                const bHit = logoBoxes.filter(lb => hit(b.box, lb)).length;
                if (aHit !== bHit) return aHit - bHit;
                return minClearance(b.box) - minClearance(a.box);
            })[0];
            text(svg, bestMean.x, bestMean.y, meanStr, 'chart-axis', {
                'text-anchor': bestMean.anchor,
                style: 'paint-order: stroke; stroke: #fbfaf8; stroke-width: 4px; stroke-linejoin: round;'
            });

            // Collision-aware label placement with exact canvas text width, mean/frontier penalties, and optional leaders
            const placed = [bestMean.box];
            const segIntersectsBox = (ax, ay, bx, by, box) => {
                for (let k = 0; k <= 12; k++) {
                    const t = k / 12;
                    const sx = ax + (bx - ax) * t, sy = ay + (by - ay) * t;
                    if (sx >= box.x - 2 && sx <= box.x + box.w + 2 && sy >= box.y - 2 && sy <= box.y + box.h + 2) return true;
                }
                return false;
            };
            const frontierHits = box => {
                let n = 0;
                for (let i = 0; i < frontierPts.length - 1; i++) {
                    if (segIntersectsBox(frontierPts[i].x, frontierPts[i].y, frontierPts[i + 1].x, frontierPts[i + 1].y, box)) n++;
                }
                return n;
            };
            const measureCtx = document.createElement('canvas').getContext('2d');
            const labelWidth = str => {
                let m = 0;
                if (measureCtx) {
                    measureCtx.font = "600 11.5px -apple-system, BlinkMacSystemFont, 'Inter', sans-serif";
                    m = measureCtx.measureText(str).width;
                }
                return Math.max(40, Math.ceil(Math.max(m, str.length * 6.4)) + 6);
            };

            [...coords].sort((a, b) => b.y - a.y || a.x - b.x).forEach(p => {
                const w = labelWidth(p.row.model), h = 15, gap = badgeR + 5;
                const makeCand = (lx, ly, anchor) => ({
                    lx, ly, anchor,
                    box: { x: anchor === 'start' ? lx : anchor === 'end' ? lx - w : lx - w / 2, y: ly - 11, w, h }
                });
                const yOffsets = [4, -badgeR - 6, badgeR + 14, -badgeR - 23, badgeR + 31, -badgeR - 41, badgeR + 49, -badgeR - 59];
                const xOffsets = [gap, gap + 24, gap + 56, gap + 96];
                const cands = [];
                xOffsets.forEach(dx => yOffsets.forEach(dy => cands.push(makeCand(p.x + dx, p.y + dy, 'start'))));
                xOffsets.forEach(dx => yOffsets.forEach(dy => cands.push(makeCand(p.x - dx, p.y + dy, 'end'))));
                [0, 32, -32, 68, -68].forEach(dx => yOffsets.forEach(dy => cands.push(makeCand(p.x + dx, p.y + dy, 'middle'))));

                const distToBox = box => {
                    const dx = Math.max(box.x - p.x, 0, p.x - (box.x + box.w));
                    const dy = Math.max(box.y - p.y, 0, p.y - (box.y + box.h));
                    return Math.hypot(dx, dy);
                };
                const score = c => {
                    const lHits = logoBoxes.filter(b => hit(c.box, b)).length;
                    const pHits = placed.filter(b => hit(c.box, b)).length;
                    const mCross = (c.box.y <= meanY + 2 && c.box.y + c.box.h >= meanY - 2) ? 1 : 0;
                    const fCross = frontierHits(c.box);
                    return (inside(c.box) ? 0 : 1e6)
                        + lHits * 25000
                        + pHits * 10000
                        + fCross * 1200
                        + mCross * 600
                        + distToBox(c.box) * 2;
                };
                const best = cands.slice().sort((a, b) => score(a) - score(b))[0];
                placed.push(best.box);
                p.lx = best.lx; p.ly = best.ly; p.anchor = best.anchor;
                const bx = Math.max(best.box.x, Math.min(p.x, best.box.x + best.box.w));
                const by = Math.max(best.box.y, Math.min(p.y, best.box.y + best.box.h));
                const dist = Math.hypot(bx - p.x, by - p.y);
                if (dist > badgeR + 8) {
                    p.leader = {
                        x1: p.x + ((bx - p.x) / dist) * (badgeR + 1.5),
                        y1: p.y + ((by - p.y) / dist) * (badgeR + 1.5),
                        x2: bx, y2: by
                    };
                }
            });

            coords.forEach((p, idx) => {
                const delay = 60 + idx * 45;
                const g = svgEl('g', {}, svg);
                if (p.leader) {
                    const ldr = svgEl('line', {
                        x1: p.leader.x1, y1: p.leader.y1, x2: p.leader.x2, y2: p.leader.y2,
                        stroke: '#b7c2c8', 'stroke-width': 1, class: 'chart-pop'
                    }, g);
                    animateMark(ldr, delay + 80, 'pop');
                }
                const badge = svgEl('circle', {
                    cx: p.x, cy: p.y, r: badgeR,
                    fill: '#ffffff', stroke: '#d2dbe0', 'stroke-width': 1.4, class: 'chart-pop'
                }, g);
                animateMark(badge, delay, 'pop');
                const logo = svgEl('image', {
                    x: p.x - 9.5, y: p.y - 9.5, width: 19, height: 19,
                    href: `../images/logos/${p.row.logo}.png`, preserveAspectRatio: 'xMidYMid meet',
                    class: 'chart-pop'
                }, g);
                animateMark(logo, delay, 'pop');
                const lbl = text(g, p.lx, p.ly, p.row.model, 'chart-point-label', {
                    'text-anchor': p.anchor, 'font-size': '11.5px', 'font-weight': '600', fill: C.ink,
                    style: 'paint-order: stroke; stroke: #fbfaf8; stroke-width: 3.5px; stroke-linejoin: round;'
                });
                animateMark(lbl, delay + 110, 'pop');

                const hitCircle = svgEl('circle', { cx: p.x, cy: p.y, r: badgeR + 4, fill: 'transparent', style: 'cursor: default;' }, g);
                const org = MODEL_ORGS[p.row.logo] || { name: 'Other' };
                const onMove = ev => showTip(el, [
                    p.row.model,
                    `${org.name} · ${p.row.agent}`,
                    `Overall ${p.row.overall.toFixed(1)}% · Issue ${p.row.issue.toFixed(1)}% · Solution ${p.row.solution.toFixed(1)}%`,
                    `Avg wall-clock ${p.time.minutes.toFixed(1)} min (${p.time.samples} published traces)`
                ], ev);
                hitCircle.addEventListener('mouseenter', onMove);
                hitCircle.addEventListener('mousemove', onMove);
                hitCircle.addEventListener('mouseleave', () => hideTip(el));
            });

            if (reanimate && !REDUCE && el.classList.contains('is-visible')) {
                el.classList.add('is-reset');
                el.classList.remove('is-visible');
                void el.offsetWidth;
                el.classList.remove('is-reset');
                requestAnimationFrame(() => el.classList.add('is-visible'));
            }
        }
        draw(false);
    }

    const renderers = {
        'fig-leaderboard': renderLeaderboard,
        'fig-composition': renderComposition,
        'fig-pipeline': renderPipeline,
        'fig-categories': renderCategoryBars,
        'fig-pareto': renderPareto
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
        syncInstitutionsList();
        syncLeaderboardTable();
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
