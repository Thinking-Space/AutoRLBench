/* Figures and source notes for AutoRLBench v1.0.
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
        'Claude-Fable-5.2': { agent: 'Claude Code', logo: 'anthropic', short: 'F-5.2', petal: '#E49B80', ring: '#C47356' },
        'Claude-Opus-5.5': { agent: 'Claude Code', logo: 'anthropic', short: 'O-5.5', petal: '#F0C7B5', ring: '#D49E87' },
        'Claude-Opus-5.6': { agent: 'Claude Code', logo: 'anthropic', short: 'O-5.6', petal: '#E8B19A', ring: '#C9896E' },
        'Claude-Sonnet-5.6': { agent: 'Claude Code', logo: 'anthropic', short: 'S-5.6', petal: '#D97C5E', ring: '#B55537' },
        'GLM-5.3': { agent: 'Claude Code', logo: 'glm', short: 'GLM5.3', petal: '#B4B7CC', ring: '#868AA6' },
        'GLM-5.4': { agent: 'Claude Code', logo: 'glm', short: 'GLM5.4', petal: '#8A8FB0', ring: '#60668A' },
        'Kimi-K3.1-Pro': { agent: 'Claude Code', logo: 'kimi', short: 'Kimi', petal: '#A5B68D', ring: '#778C5C' },
        'Grok-4.7': { agent: 'Grok Build', logo: 'xai', short: 'Grok', petal: '#B5B0A4', ring: '#857F73' },
        'Qwen4-Max': { agent: 'Qwen Code', logo: 'qwen', short: 'Qwen4', petal: '#9B8DD6', ring: '#7161B5' },
        'MiniMax-M4': { agent: 'Minimax Code', logo: 'minimax', short: 'MM-M4', petal: '#D989A2', ring: '#B55F7B' },
        'GPT-6.2-Astra': { agent: 'Codex', logo: 'openai', short: '6.2-A', petal: '#7CA4C7', ring: '#4C79A3' },
        'GPT-6.2-Sol': { agent: 'Codex', logo: 'openai', short: '6.2-S', petal: '#9EBED9', ring: '#6F95B8' },
        'GPT-6.3-Astra': { agent: 'Codex', logo: 'openai', short: '6.3-A', petal: '#5886B0', ring: '#2D5E8C' },
        'DeepSeek-V4.1-Flash-1017': { agent: 'DeepSeek Harness', logo: 'deepseek', short: 'DS-10', petal: '#9BA4DC', ring: '#6F79B8' },
        'DeepSeek-V4.1-Flash-1214': { agent: 'DeepSeek Harness', logo: 'deepseek', short: 'DS-12', petal: '#6E7BC8', ring: '#4A57A8' },
        'HY4': { agent: 'Claude Code', logo: 'hunyuan', short: 'HY4', petal: '#6BB8D9', ring: '#3E92B5' },
        'Gemini-4-Neon': { agent: 'Antigravity', logo: 'googlegemini', short: 'Neon', petal: '#4E9A7A', ring: '#2B7A5A' },
        'Gemini-4-Carbon': { agent: 'Antigravity', logo: 'googlegemini', short: 'Carb', petal: '#78B79A', ring: '#458F6D' },
        'Gemini-Helium': { agent: 'Antigravity', logo: 'googlegemini', short: 'Hel', petal: '#A1CEB7', ring: '#6CA688' }
    };

    // Analysis aggregates synced to latest-results.json and the 510 published traces.
    const ANALYSIS_DATA = {
        // False-healthy verdicts among failed public Issue runs (282 total, 48 false-healthy = 17.0%).
        falseHealthy: [
            ['GPT-6.2-Astra', 8, 17],
            ['GPT-6.3-Astra', 6, 15],
            ['GPT-6.2-Sol', 5, 17],
            ['Qwen4-Max', 6, 21],
            ['GLM-5.3', 6, 22],
            ['Gemini-4-Neon', 2, 9],
            ['GLM-5.4', 4, 20],
            ['HY4', 4, 21],
            ['Claude-Opus-5.5', 3, 19],
            ['Claude-Fable-5.2', 2, 17],
            ['MiniMax-M4', 1, 22],
            ['Grok-4.7', 1, 22],
            ['DeepSeek-V4.1-Flash-1214', 0, 21],
            ['DeepSeek-V4.1-Flash-1017', 0, 17],
            ['Kimi-K3.1-Pro', 0, 22]
        ],
        // Top-10 pairwise co-solve matrix across 95 tracked evaluations (72 Issue + 23 Solution).
        chordModels: [
            'Gemini-4-Neon', 'GPT-6.3-Astra', 'GPT-6.2-Astra', 'Gemini-4-Carbon',
            'Gemini-Helium', 'GPT-6.2-Sol', 'Claude-Sonnet-5.6', 'Claude-Opus-5.6',
            'DeepSeek-V4.1-Flash-1214', 'Claude-Fable-5.2'
        ],
        chordSolved: [53, 36, 25, 18, 19, 19, 7, 8, 5, 12],
        chordUnique: [10, 0, 2, 1, 1, 1, 1, 0, 1, 1],
        chordMatrix: [
            [53, 29, 18, 14, 14, 13, 4, 6, 3, 11],
            [29, 36, 21, 10, 10, 16, 5, 5, 3, 7],
            [18, 21, 25, 6, 7, 13, 4, 4, 2, 4],
            [14, 10, 6, 18, 3, 4, 0, 1, 1, 4],
            [14, 10, 7, 3, 19, 7, 3, 2, 1, 3],
            [13, 16, 13, 4, 7, 19, 4, 3, 2, 3],
            [4, 5, 4, 0, 3, 4, 7, 4, 2, 1],
            [6, 5, 4, 1, 2, 3, 4, 8, 1, 2],
            [3, 3, 2, 1, 1, 2, 2, 1, 5, 1],
            [11, 7, 4, 4, 3, 3, 1, 2, 1, 12]
        ],
        oracleSteps: [
            { label: 'Gemini-4-Neon (#1)', val: 53, color: '#4E9A7A' },
            { label: 'Neon + GPT-6.2-Astra', val: 60, color: '#5886B0' },
            { label: 'Top 3 union', val: 63, color: '#7CA4C7' },
            { label: 'Top 5 union', val: 69, color: '#D97C5E' },
            { label: 'All 19 union', val: 75, color: '#1F5689' },
            { label: 'Unsolved by all 19', val: 20, color: '#8F243B' }
        ]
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

    // Release snapshot, 30 Dec 2026. The same case can appear in both tracks.
    const BENCHMARK_DATA = {
        // Category, distinct cases, Issue tasks, Solution tasks (evaluation sheet labels).
        categories: [
            ['Configuration', 5, 5, 0],
            ['Reward', 5, 4, 2],
            ['Data', 4, 4, 2],
            ['Environment', 5, 4, 2],
            ['Algorithm', 30, 30, 11],
            ['Infrastructure', 27, 27, 9]
        ],
        domainsCount: [
            ['Math & Logic', 39],
            ['Agentic & Tool Use', 12],
            ['Robotics', 10],
            ['Code & SQL', 6],
            ['CUA / GUI', 4],
            ['Multi-Agent', 2],
            ['Question Answering', 2],
            ['Alignment', 1]
        ],
        contributions: { received: 345, kept: 76 },
        splits: [
            { label: 'Issue (74)', publicCount: 22, heldoutCount: 52 },
            { label: 'Solution (26)', publicCount: 12, heldoutCount: 14 }
        ],
        // [Issue, Solution] avg@3 percentages in category order, skipping missing rounds per task.
        categoryPassRates: {
            all: [[12.3, null], [5.7, 12.3], [9.6, 0.0], [17.1, 15.8], [12.7, 17.2], [9.5, 14.6]],
            'Gemini-4-Neon': [[66.7, null], [0.0, 0.0], [33.3, 0.0], [75.0, 66.7], [59.4, 57.6], [61.7, 37.0]],
            'GPT-6.3-Astra': [[20.0, null], [33.3, 50.0], [33.3, 0.0], [41.7, 50.0], [32.2, 43.9], [30.9, 29.6]],
            'GPT-6.2-Astra': [[33.3, null], [41.7, 0.0], [8.3, 0.0], [33.3, 33.3], [22.2, 42.4], [17.3, 14.8]],
            'Gemini-4-Carbon': [[20.0, null], [0.0, 0.0], [33.3, 0.0], [33.3, 33.3], [22.2, 24.2], [22.2, 14.8]],
            'Gemini-Helium': [[6.7, null], [0.0, 0.0], [16.7, 0.0], [0.0, 0.0], [23.3, 27.3], [11.1, 7.4]],
            'GPT-6.2-Sol': [[13.3, null], [33.3, 33.3], [8.3, 0.0], [25.0, 33.3], [11.1, 24.2], [8.6, 14.8]],
            'Claude-Sonnet-5.6': [[13.3, null], [0.0, 50.0], [0.0, 0.0], [25.0, 16.7], [13.3, 12.1], [2.5, 14.8]],
            'Claude-Opus-5.6': [[0.0, null], [0.0, 33.3], [8.3, 0.0], [8.3, 0.0], [10.6, 18.2], [6.2, 9.3]],
            'DeepSeek-V4.1-Flash-1214': [[6.7, null], [0.0, 50.0], [0.0, 0.0], [16.7, 0.0], [11.1, 9.1], [3.7, 18.5]],
            'Claude-Fable-5.2': [[6.7, null], [0.0, 0.0], [0.0, 0.0], [25.0, 0.0], [10.0, 16.7], [8.6, 12.5]],
            'Claude-Opus-5.5': [[6.7, null], [0.0, 0.0], [8.3, 0.0], [16.7, 16.7], [10.0, 15.2], [1.2, 11.1]],
            'GLM-5.4': [[0.0, null], [0.0, 0.0], [0.0, 0.0], [16.7, 16.7], [4.4, 0.0], [1.2, 22.2]],
            'MiniMax-M4': [[0.0, null], [0.0, 0.0], [8.3, 0.0], [0.0, 0.0], [3.3, 12.1], [0.0, 22.2]],
            'DeepSeek-V4.1-Flash-1017': [[6.7, null], [0.0, 0.0], [16.7, 0.0], [0.0, 16.7], [3.3, 6.1], [3.7, 3.7]],
            'HY4': [[0.0, null], [0.0, 0.0], [8.3, 0.0], [8.3, 0.0], [0.0, 6.1], [1.2, 18.5]],
            'Qwen4-Max': [[6.7, null], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [2.2, 6.1], [0.0, 3.7]],
            'Grok-4.7': [[26.7, null], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [3.3, 0.0], [0.0, 11.1]],
            'Kimi-K3.1-Pro': [[0.0, null], [0.0, 0.0], [0.0, 0.0], [0.0, 16.7], [0.0, 3.0], [1.2, 7.4]],
            'GLM-5.3': [[0.0, null], [0.0, 16.7], [0.0, 0.0], [0.0, 0.0], [0.0, 3.0], [0.0, 3.7]]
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

    /* Participating institutions: every institution that has contributed a task
       (all current and retired submitters) plus core members. */
    const RELEASE_INSTITUTIONS = [
        'Tsinghua University',
        'Stanford University',
        'University of Illinois Urbana-Champaign',
        'ETH Zurich',
        'University of Pennsylvania',
        'Duke University',
        'Johns Hopkins University',
        'The University of Texas at Austin',
        'University of California San Diego',
        'Nanyang Technological University',
        'Peking University',
        'University of Chinese Academy of Sciences',
        'Nanjing University',
        'University of Hong Kong',
        'Hong Kong University of Science and Technology',
        'Fudan University',
        'Shanghai Jiao Tong University',
        'Shanghai Innovation Institute',
        'ShanghaiTech University',
        'LMU Munich',
        'Korea University',
        'Tohoku University',
        'Northeastern University',
        'Indiana University Bloomington',
        'Iowa State University',
        'Oregon State University',
        'Brigham Young University',
        'Southwest Jiaotong University',
        'FoundryAI',
        'FusionBrain Lab'
    ];

    /* Keep the top institution list synced with RELEASE_INSTITUTIONS. */
    function syncInstitutionsList() {
        const list = document.getElementById('release-institutions-list');
        if (!list || !RELEASE_INSTITUTIONS.length) return;
        const logos = typeof INSTITUTION_LOGOS !== 'undefined' ? INSTITUTION_LOGOS : {};
        list.textContent = '';
        RELEASE_INSTITUTIONS.forEach(name => {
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
        const { issue_tasks, solution_tasks } = window.AUTORLBENCH_RESULTS.metadata;
        const modes = [
            { key: 'overall', label: 'Overall', field: 'overall', seField: 'overall_se', max: 60, subtitle: 'Overall avg@3 = (Issue + Solution) / 2' },
            { key: 'issue', label: `Issue (${issue_tasks})`, field: 'issue', seField: 'issue_se', max: 70, subtitle: `Issue avg@3 across ${issue_tasks} tasks` },
            { key: 'solution', label: `Solution (${solution_tasks})`, field: 'solution', seField: 'solution_se', max: 60, subtitle: `Solution avg@3 across ${solution_tasks} tasks` }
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
            const ticks = Array.from({ length: mode.max / 10 + 1 }, (_, i) => i * 10);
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

    /* Fig. 2 — Task composition, curation and public vs. held-out splits. */
    function renderComposition(el) {
        const { received, kept } = BENCHMARK_DATA.contributions;
        const svg = make(el, 1000, 412, `AutoRLBench task composition: categories, domains, ${received} contributions curated to ${kept} tasks, and side-by-side Issue and Solution public vs. held-out splits`);
        const catColors = ['#104680', '#317CB7', '#6DADD1', '#F6B293', '#DC6D57', '#6D011F'];
        const domColors = ['#104680', '#317CB7', '#6DADD1', '#B6D7E8', '#F6B293', '#DC6D57', '#AD383B', '#6D011F'];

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

        const categories = BENCHMARK_DATA.categories.slice().sort((a, b) => b[1] - a[1]);
        drawPiePanel(`(a) Failure Categories`, categories, catColors, 160, 152, 90, 28, 288, 2, 0);
        drawPiePanel(`(b) Application Domains`, BENCHMARK_DATA.domainsCount, domColors, 486, 152, 90, 348, 288, 2, 1);

        // (c) Curation and track splits
        const sx = 674, sw = 304;
        text(svg, sx + sw / 2, 28, '(c) Task Collection', 'chart-title', { 'text-anchor': 'middle', 'font-size': '19px' });

        // Top block: community contributions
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

        // Bottom block: public and held-out counts by track
        text(svg, sx, 164, 'Public vs. Held-out by track', 'chart-label', { 'font-weight': '600', fill: C.ink, 'font-size': '12.5px' });
        const gx0 = sx + 28, gx1 = sx + sw - 4, yTop = 192, yBase = 304, gh = yBase - yTop, maxY = 60;
        [0, 20, 40, 60].forEach(t => {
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
        text(svg, sx + 147, 359, 'Held-out (54 total)', 'chart-pie-label', { 'font-size': '11px' });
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
                lines: ['Checks the verdict, faulty components, and causal', 'mechanisms against the hidden reference.']
            },
            {
                x: 586, y: 180, w: 390, h: 130, tag: 'STAGE 03B · SOLUTION VERIFIER', title: 'Clean Rerun & Metric Grading',
                fill: '#f9f3f3', stroke: '#9a4038', accent: '#9a4038',
                lines: ['Reruns the original experiment and checks the new', 'metrics against preset thresholds.']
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

    let logoClipSeq = 0;
    function drawLogoBadge(svg, defs, cx, cy, r, logoKey, ringColor, extraAttrs = {}) {
        const g = svgEl('g', extraAttrs, svg);
        svgEl('circle', { cx, cy, r, fill: '#ffffff', stroke: ringColor, 'stroke-width': 1.8 }, g);
        const cid = `rel-logo-clip-${++logoClipSeq}`;
        const cp = svgEl('clipPath', { id: cid }, defs);
        svgEl('circle', { cx, cy, r: Math.max(2, r - 2.1) }, cp);
        const sz = Math.max(4, (r - 2.3) * 2);
        svgEl('image', {
            x: cx - sz / 2, y: cy - sz / 2, width: sz, height: sz,
            href: `../images/logos/${logoKey}.png`, preserveAspectRatio: 'xMidYMid meet',
            'clip-path': `url(#${cid})`
        }, g);
        return g;
    }

    function getTraceStatsByModel() {
        const runs = (window.AUTORLBENCH_RUNS || []).concat(window.AUTORLBENCH_RETRY_RUNS || []);
        const acc = {};
        runs.forEach(r => {
            if (!r.model) return;
            const e = acc[r.model] || (acc[r.model] = { iSteps: [], sSteps: [], pMin: [], fMin: [], allSteps: [] });
            if (r.steps > 0) {
                e.allSteps.push(r.steps);
                if (r.level === 'issue') e.iSteps.push(r.steps);
                else if (r.level === 'solution') e.sSteps.push(r.steps);
            }
            if (r.durationMs > 0) {
                const mins = r.durationMs / 60000;
                if (r.passed) e.pMin.push(mins);
                else e.fMin.push(mins);
            }
        });
        const avg = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
        const out = {};
        Object.entries(acc).forEach(([model, e]) => {
            out[model] = {
                steps: avg(e.allSteps),
                stepsI: avg(e.iSteps),
                stepsS: avg(e.sSteps),
                passMin: avg(e.pMin),
                failMin: avg(e.fMin)
            };
        });
        return out;
    }

    /* Analysis Fig. A — Paired Issue/Solution outcomes (398 tracked task-model pairs) & steps by track. */
    function renderDivergence(el) {
        const modes = [
            { key: 'flow', label: 'Issue/Solution scores' },
            { key: 'effort', label: 'Steps by track' }
        ];
        let active = 'flow';

        let bar = el.querySelector('.release-chart-tabs');
        if (!bar) {
            bar = document.createElement('div');
            bar.className = 'release-chart-tabs';
            el.prepend(bar);
        }
        bar.textContent = '';
        const group = document.createElement('div');
        group.className = 'release-tab-group';
        bar.append(group);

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
                draw();
            });
            buttons[m.key] = btn;
            group.appendChild(btn);
        });

        function draw() {
            hideTip(el);
            if (active === 'flow') {
                const W = 920, H = 282;
                const svg = make(el, W, H, 'Paired Issue and Solution outcomes across 398 matched tracked pairs');
                const defs = svgEl('defs', {}, svg);
                const xL = 200, xR = 696, wNode = 20;

                text(svg, xL + wNode / 2, 22, 'Issue', 'chart-x-label', { 'text-anchor': 'middle', 'font-weight': '700', fill: C.ink });
                text(svg, xR + wNode / 2, 22, 'Solution', 'chart-x-label', { 'text-anchor': 'middle', 'font-weight': '700', fill: C.ink });

                const yTop = 38, hPP = 44, hPM = 60, hMP = 70, hMM = 46, gap = 16;
                const lPassY = yTop, lPassH = hPP + hPM;
                const lFailY = lPassY + lPassH + gap, lFailH = hMP + hMM;
                const rPassY = yTop, rPassH = hPP + hMP;
                const rFailY = rPassY + rPassH + gap, rFailH = hPM + hMM;

                const bands = [
                    { ly0: lPassY, ly1: lPassY + hPP, ry0: rPassY, ry1: rPassY + hPP, c1: '#4E9A7A', c2: '#4E9A7A', op: 0.72, tip: ['Both pass', '4.0% of 398 matched pairs'] },
                    { ly0: lPassY + hPP, ly1: lPassY + lPassH, ry0: rFailY, ry1: rFailY + hPM, c1: '#D97C5E', c2: '#CF6552', op: 0.64, tip: ['Issue only', '5.3% of pairs (57% of Issue passes)'] },
                    { ly0: lFailY, ly1: lFailY + hMP, ry0: rPassY + hPP, ry1: rPassY + rPassH, c1: '#5886B0', c2: '#3E82B8', op: 0.68, tip: ['Solution only', '11.3% of pairs (74% of Solution passes)'] },
                    { ly0: lFailY + hMP, ly1: lFailY + lFailH, ry0: rFailY + hPM, ry1: rFailY + rFailH, c1: '#9aa7b0', c2: '#9aa7b0', op: 0.24, tip: ['Neither passes', '79.4% of matched pairs'] }
                ];

                const ribbons = [];
                bands.forEach((b, idx) => {
                    const gid = `div-g-${idx}`;
                    const lg = svgEl('linearGradient', { id: gid, x1: '0%', y1: '0%', x2: '100%', y2: '0%' }, defs);
                    svgEl('stop', { offset: '0%', 'stop-color': b.c1 }, lg);
                    svgEl('stop', { offset: '100%', 'stop-color': b.c2 }, lg);
                    const mx = (xL + wNode + xR) / 2;
                    const d = `M ${xL + wNode} ${b.ly0} C ${mx} ${b.ly0}, ${mx} ${b.ry0}, ${xR} ${b.ry0} L ${xR} ${b.ry1} C ${mx} ${b.ry1}, ${mx} ${b.ly1}, ${xL + wNode} ${b.ly1} Z`;
                    const p = svgEl('path', { d, fill: `url(#${gid})`, opacity: b.op, style: 'transition: opacity .15s ease; cursor: default;' }, svg);
                    p.dataset.baseOp = String(b.op);
                    ribbons.push(p);
                    const onMove = ev => {
                        ribbons.forEach(r => { r.style.opacity = r === p ? '0.92' : '0.12'; });
                        showTip(el, b.tip, ev);
                    };
                    p.addEventListener('mouseenter', onMove);
                    p.addEventListener('mousemove', onMove);
                    p.addEventListener('mouseleave', () => {
                        ribbons.forEach(r => { r.style.opacity = r.dataset.baseOp; });
                        hideTip(el);
                    });
                });

                text(svg, (xL + wNode + xR) / 2, yTop + 26, 'Both pass · 4.0%', 'chart-value', { 'text-anchor': 'middle', fill: '#fff', 'font-weight': '700', style: 'pointer-events:none;' });
                text(svg, xL + wNode + 90, lPassY + hPP + 34, 'Issue only · 5.3%', 'chart-value', { 'text-anchor': 'start', fill: C.ink, 'font-weight': '600', style: 'pointer-events:none;' });
                text(svg, xR - 90, rPassY + hPP + 38, 'Solution only · 11.3%', 'chart-value', { 'text-anchor': 'end', fill: C.ink, 'font-weight': '600', style: 'pointer-events:none;' });
                text(svg, (xL + wNode + xR) / 2, lFailY + hMP + 27, 'Neither · 79.4%', 'chart-axis', { 'text-anchor': 'middle', style: 'pointer-events:none;' });

                svgEl('rect', { x: xL, y: lPassY, width: wNode, height: lPassH, rx: 3.5, fill: '#4E9A7A' }, svg);
                text(svg, xL - 12, lPassY + lPassH / 2 - 3, 'Pass', 'chart-value', { 'text-anchor': 'end', 'font-weight': '700' });
                text(svg, xL - 12, lPassY + lPassH / 2 + 13, '9.3%', 'chart-axis', { 'text-anchor': 'end' });

                svgEl('rect', { x: xL, y: lFailY, width: wNode, height: lFailH, rx: 3.5, fill: '#8b97a2' }, svg);
                text(svg, xL - 12, lFailY + lFailH / 2 - 3, 'Fail', 'chart-value', { 'text-anchor': 'end', 'font-weight': '700' });
                text(svg, xL - 12, lFailY + lFailH / 2 + 13, '90.7%', 'chart-axis', { 'text-anchor': 'end' });

                svgEl('rect', { x: xR, y: rPassY, width: wNode, height: rPassH, rx: 3.5, fill: '#3E82B8' }, svg);
                text(svg, xR + wNode + 12, rPassY + rPassH / 2 - 3, 'Pass', 'chart-value', { 'text-anchor': 'start', 'font-weight': '700' });
                text(svg, xR + wNode + 12, rPassY + rPassH / 2 + 13, '15.3%', 'chart-axis', { 'text-anchor': 'start' });

                svgEl('rect', { x: xR, y: rFailY, width: wNode, height: rFailH, rx: 3.5, fill: '#CF6552' }, svg);
                text(svg, xR + wNode + 12, rFailY + rFailH / 2 - 3, 'Fail', 'chart-value', { 'text-anchor': 'start', 'font-weight': '700' });
                text(svg, xR + wNode + 12, rFailY + rFailH / 2 + 13, '84.7%', 'chart-axis', { 'text-anchor': 'start' });
            } else {
                const traceStats = getTraceStatsByModel();
                const allRows = getLeaderboardRows();
                const keep = new Set([
                    'Gemini-4-Neon', 'GPT-6.3-Astra', 'GPT-6.2-Astra', 'GPT-6.2-Sol',
                    'Claude-Fable-5.2', 'DeepSeek-V4.1-Flash-1214', 'GLM-5.4',
                    'Claude-Opus-5.5', 'MiniMax-M4', 'HY4', 'Qwen4-Max'
                ]);
                const list = allRows
                    .filter(r => keep.has(r.model) && traceStats[r.model]?.stepsI != null && traceStats[r.model]?.stepsS != null)
                    .map(r => ({ row: r, sI: traceStats[r.model].stepsI, sS: traceStats[r.model].stepsS }));

                const W = 920, rowH = 31, topY = 40, x0 = 228, x1 = 805, maxS = 440;
                const H = topY + list.length * rowH + 34;
                const sx = v => x0 + (Math.min(v, maxS) / maxS) * (x1 - x0);
                const svg = make(el, W, H, 'Average agent steps per rollout on Issue vs. Solution');
                const defs = svgEl('defs', {}, svg);

                svgEl('circle', { cx: x0 + 6, cy: 16, r: 5, fill: '#3E82B8' }, svg);
                text(svg, x0 + 16, 20, 'Issue', 'chart-legend-text');
                svgEl('circle', { cx: x0 + 78, cy: 16, r: 5, fill: '#CF6552' }, svg);
                text(svg, x0 + 88, 20, 'Solution', 'chart-legend-text');

                [0, 100, 200, 300, 400].forEach(t => {
                    svgEl('line', { x1: sx(t), y1: topY - 4, x2: sx(t), y2: H - 24, class: 'chart-grid', 'stroke-dasharray': t === 0 ? '' : '3 3' }, svg);
                    text(svg, sx(t), H - 8, `${t}`, 'chart-axis', { 'text-anchor': 'middle' });
                });

                list.forEach(({ row, sI, sS }, i) => {
                    const y = topY + i * rowH + rowH / 2;
                    if (i > 0) svgEl('line', { x1: 16, y1: y - rowH / 2, x2: W - 16, y2: y - rowH / 2, stroke: '#e8eff2', 'stroke-width': 0.8 }, svg);
                    drawLogoBadge(svg, defs, 28, y, 9.5, row.logo, row.ring || '#7f8c96');
                    text(svg, 45, y + 4, row.model, 'chart-label', { 'font-weight': '600', fill: C.ink, 'font-size': '12px' });

                    const xi = sx(sI), xs = sx(sS);
                    svgEl('line', { x1: xi, y1: y, x2: xs, y2: y, stroke: xs >= xi ? '#CF6552' : '#3E82B8', 'stroke-width': 3.5, 'stroke-linecap': 'round', opacity: 0.52 }, svg);
                    svgEl('circle', { cx: xi, cy: y, r: 5, fill: '#3E82B8', stroke: C.white, 'stroke-width': 1.2 }, svg);
                    svgEl('circle', { cx: xs, cy: y, r: 5, fill: '#CF6552', stroke: C.white, 'stroke-width': 1.2 }, svg);

                    text(svg, x1 + 12, y + 4, `${Math.round(sI)} → ${Math.round(sS)}`, 'chart-axis', {
                        'font-size': '12px', fill: sS >= sI * 1.6 ? '#CF6552' : C.muted, 'font-weight': sS >= sI * 1.6 ? '700' : '500'
                    });

                    const hit = svgEl('rect', { x: 16, y: y - rowH / 2, width: W - 32, height: rowH, fill: 'transparent' }, svg);
                    const onMove = ev => showTip(el, [row.model, `Issue ${sI.toFixed(1)} steps · Solution ${sS.toFixed(1)} steps`], ev);
                    hit.addEventListener('mouseenter', onMove);
                    hit.addEventListener('mousemove', onMove);
                    hit.addEventListener('mouseleave', () => hideTip(el));
                });
            }
        }
        draw();
    }

    /* Analysis Fig. B — Share of failed public Issue runs classified as healthy. */
    function renderFalseHealthy(el) {
        const rows = ANALYSIS_DATA.falseHealthy
            .map(([model, fh, den]) => ({ model, fh, den, rate: (fh / den) * 100, meta: MODEL_META[model] || { logo: 'openai', ring: '#68727c' } }))
            .sort((a, b) => b.rate - a.rate || b.fh - a.fh);

        const W = 920, rowH = 26, topY = 26, x0 = 236, x1 = 840, maxR = 55;
        const H = topY + rows.length * rowH + 28;
        const sx = v => x0 + (Math.min(v, maxR) / maxR) * (x1 - x0);
        const svg = make(el, W, H, 'Share of failed public Issue runs classified as healthy');
        const defs = svgEl('defs', {}, svg);

        [0, 15, 30, 45].forEach(t => {
            svgEl('line', { x1: sx(t), y1: topY - 4, x2: sx(t), y2: H - 22, class: 'chart-grid', 'stroke-dasharray': t === 0 ? '' : '3 3' }, svg);
            text(svg, sx(t), H - 6, `${t}%`, 'chart-axis', { 'text-anchor': 'middle' });
        });

        svgEl('line', { x1: sx(17), y1: topY - 6, x2: sx(17), y2: H - 22, stroke: '#CF6552', 'stroke-width': 1.4, 'stroke-dasharray': '4 3' }, svg);
        text(svg, sx(17) + 6, 16, 'mean 17.0%', 'chart-axis', { fill: '#CF6552', 'font-weight': '600', 'font-size': '12px' });

        rows.forEach((r, i) => {
            const y = topY + i * rowH + rowH / 2;
            drawLogoBadge(svg, defs, 24, y, 9, r.meta.logo, r.meta.ring);
            text(svg, 40, y + 4, r.model, 'chart-label', { 'font-weight': r.rate >= 28 ? '600' : '500', fill: C.ink, 'font-size': '12px' });

            const bw = Math.max(sx(r.rate) - x0, 2);
            const col = r.rate >= 28 ? '#CF6552' : r.rate > 0 ? '#E69A75' : '#cfd6dc';
            const bar = svgEl('rect', { x: x0, y: y - 7.5, width: bw, height: 15, rx: 3, fill: col, opacity: r.rate > 0 ? 0.92 : 0.45, class: 'chart-hbar' }, svg);
            animateMark(bar, i * 28, 'hbar');
            text(svg, x0 + bw + 8, y + 4, `${r.rate.toFixed(0)}%`, 'chart-value', {
                'font-size': '12px', fill: r.rate >= 28 ? '#CF6552' : C.muted, 'font-weight': r.rate >= 28 ? '700' : '500'
            });

            const hit = svgEl('rect', { x: 12, y: y - rowH / 2, width: W - 24, height: rowH, fill: 'transparent' }, svg);
            const onMove = ev => showTip(el, [r.model, `${r.fh} of ${r.den} failed Issue runs labeled healthy (${r.rate.toFixed(1)}%)`], ev);
            hit.addEventListener('mouseenter', onMove);
            hit.addEventListener('mousemove', onMove);
            hit.addEventListener('mouseleave', () => hideTip(el));
        });
    }

    /* Analysis Fig. C — Unified single-canvas Top-12 ranked bar strip + 2x3 Nightingale Roses. */
    function renderCategoryRoses(el) {
        const allRows = getLeaderboardRows()
            .sort((a, b) => Number(b.overall.toFixed(1)) - Number(a.overall.toFixed(1)) || a.index - b.index);
        if (!allRows.length) return;

        const top12 = allRows.slice(0, 12);
        const catOrder = ['Algorithm', 'Infrastructure', 'Environment', 'Configuration', 'Reward', 'Data'];
        const catIndexByName = {};
        BENCHMARK_DATA.categories.forEach(([name], idx) => { catIndexByName[name] = idx; });
        const cats = catOrder.map(name => {
            const idx = catIndexByName[name];
            const [, , issueN, solN] = BENCHMARK_DATA.categories[idx];
            return { name, idx, issueN, solN };
        });

        const modes = [
            { key: 'issue', label: 'Issue (74)' },
            { key: 'solution', label: 'Solution (26)' },
            { key: 'overall', label: 'Overall' }
        ];
        let active = 'issue';
        let pinned = null;

        let bar = el.querySelector('.release-chart-tabs');
        if (!bar) {
            bar = document.createElement('div');
            bar.className = 'release-chart-tabs';
            el.prepend(bar);
        }
        bar.textContent = '';
        const group = document.createElement('div');
        group.className = 'release-tab-group';
        bar.append(group);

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
                draw();
            });
            buttons[m.key] = btn;
            group.appendChild(btn);
        });

        const getScore = (modelName, catIdx, mode) => {
            const pair = BENCHMARK_DATA.categoryPassRates[modelName]?.[catIdx];
            if (!pair) return null;
            if (mode === 'issue') return pair[0];
            if (mode === 'solution') return pair[1];
            return pair[1] == null ? pair[0] : (pair[0] + pair[1]) / 2;
        };

        function draw() {
            hideTip(el);
            const N = top12.length;
            const W = 900, H = 742;
            const svg = make(el, W, H, `Per-category pass rates across top 12 models (${active})`);
            const defs = svgEl('defs', {}, svg);

            const interactiveNodes = [];
            const applyHighlight = target => {
                const focus = target || pinned;
                interactiveNodes.forEach(node => {
                    node.style.opacity = (!focus || node.dataset.model === focus) ? node.dataset.baseOp : '0.16';
                });
            };
            const bindModel = (node, row, baseOp = '1') => {
                node.dataset.model = row.model;
                node.dataset.baseOp = baseOp;
                node.style.transition = 'opacity .15s ease';
                node.style.cursor = 'pointer';
                interactiveNodes.push(node);
                const onMove = ev => {
                    applyHighlight(row.model);
                    const lines = [
                        `${row.model} (${row.agent})`,
                        ...cats.map(c => {
                            const v = getScore(row.model, c.idx, active);
                            return `${c.name}: ${v == null ? '—' : v.toFixed(1) + '%'}`;
                        })
                    ];
                    showTip(el, lines, ev);
                };
                node.addEventListener('mouseenter', onMove);
                node.addEventListener('mousemove', onMove);
                node.addEventListener('mouseleave', () => { applyHighlight(null); hideTip(el); });
                node.addEventListener('click', () => {
                    pinned = pinned === row.model ? null : row.model;
                    applyHighlight(null);
                });
            };

            // Top ranked bar strip (y: 22 .. 150)
            const x0 = 58, x1 = W - 36, yTop = 22, yBase = 98, plotH = yBase - yTop;
            const maxVal = active === 'issue' ? 65 : active === 'solution' ? 50 : 55;
            [0, 20, 40, 60].filter(t => t <= maxVal).forEach(t => {
                const yy = yBase - (t / maxVal) * plotH;
                svgEl('line', { x1: x0, y1: yy, x2: x1, y2: yy, class: 'chart-grid', 'stroke-dasharray': t === 0 ? '' : '3 3' }, svg);
                text(svg, x0 - 10, yy + 4, `${t}%`, 'chart-axis', { 'text-anchor': 'end', 'font-size': '11.5px' });
            });

            const stepX = (x1 - x0) / N, barW = Math.min(stepX * 0.46, 30);
            top12.forEach((row, i) => {
                const cx = x0 + stepX * (i + 0.5);
                const val = active === 'issue' ? row.issue : active === 'solution' ? row.solution : row.overall;
                const bh = Math.max((Math.min(val, maxVal) / maxVal) * plotH, 3);
                const by = yBase - bh;
                const g = svgEl('g', {}, svg);
                svgEl('rect', { x: cx - barW / 2, y: by, width: barW, height: bh, rx: 3, fill: row.petal || C.navy, opacity: val > 0 ? 0.94 : 0.3 }, g);
                text(g, cx, by - 5, val.toFixed(0), 'chart-value', { 'text-anchor': 'middle', 'font-size': '11.5px', 'font-weight': i < 3 ? '700' : '500' });
                drawLogoBadge(g, defs, cx, yBase + 17, 11.5, row.logo, row.ring || C.ink);
                text(g, cx, yBase + 43, row.short || row.model, 'chart-axis', { 'text-anchor': 'middle', 'font-size': '11.5px', 'font-weight': i < 3 ? '600' : '400' });
                svgEl('rect', { x: x0 + stepX * i, y: yTop, width: stepX, height: 128, fill: 'transparent' }, g);
                bindModel(g, row, '1');
            });

            svgEl('line', { x1: 32, y1: 162, x2: W - 32, y2: 162, stroke: C.grid, 'stroke-width': 1 }, svg);

            // 2x3 Nightingale Roses inside the same unified canvas (area-balanced sub-linear radius)
            const colCenters = [155, 450, 745];
            const rowCenters = [296, 590];
            const rInner = 19, rMax = 79, rBadge = 109, badgeR = 13.5, scaleMax = 80;
            const radiusFor = val => {
                if (val <= 0) return rInner + 3.5;
                const norm = Math.min(val, scaleMax) / scaleMax;
                return rInner + 6 + Math.pow(norm, 0.54) * (rMax - rInner - 6);
            };

            cats.forEach((cat, cIdx) => {
                const cx = colCenters[cIdx % 3];
                const cy = rowCenters[Math.floor(cIdx / 3)];
                const isEmptySol = (active === 'solution' && cat.solN === 0);

                [25, 50, 75].forEach(pct => {
                    svgEl('circle', { cx, cy, r: radiusFor(pct), fill: 'none', stroke: '#d4dee3', 'stroke-width': 1, 'stroke-dasharray': '2 2.5' }, svg);
                });
                svgEl('circle', { cx, cy, r: rInner, fill: C.white, stroke: C.grid, 'stroke-width': 0.9 }, svg);

                const step = (Math.PI * 2) / N, pad = 0.042;
                const scored = top12.map((row, idx) => ({ row, idx, val: getScore(row.model, cat.idx, active) }));
                const top3 = scored.filter(x => x.val != null && x.val > 0)
                    .sort((a, b) => b.val - a.val || a.idx - b.idx).slice(0, 3);
                const top1 = top3[0]?.row.model || null;
                const topSet = new Set(top3.map(x => x.row.model));
                const labels = [];

                scored.forEach(({ row, idx, val }) => {
                    const aMid = -Math.PI / 2 + idx * step, a0 = aMid - step / 2 + pad, a1 = aMid + step / 2 - pad;
                    if (!isEmptySol && val != null) {
                        const rO = radiusFor(val);
                        const [x0i, y0i] = polar(cx, cy, rInner, a0), [x0o, y0o] = polar(cx, cy, rO, a0);
                        const [x1o, y1o] = polar(cx, cy, rO, a1), [x1i, y1i] = polar(cx, cy, rInner, a1);
                        const d = `M ${x0i.toFixed(1)} ${y0i.toFixed(1)} L ${x0o.toFixed(1)} ${y0o.toFixed(1)} A ${rO.toFixed(1)} ${rO.toFixed(1)} 0 0 1 ${x1o.toFixed(1)} ${y1o.toFixed(1)} L ${x1i.toFixed(1)} ${y1i.toFixed(1)} A ${rInner} ${rInner} 0 0 0 ${x0i.toFixed(1)} ${y0i.toFixed(1)} Z`;
                        const baseOp = val > 0 ? '0.92' : '0.24';
                        const petal = svgEl('path', { d, fill: row.petal || C.navy, opacity: baseOp }, svg);
                        bindModel(petal, row, baseOp);
                        if (topSet.has(row.model)) labels.push({ row, idx, aMid, rO, val, isLeader: row.model === top1 });
                    }
                    const [bx, by] = polar(cx, cy, rBadge, aMid);
                    const bg = drawLogoBadge(svg, defs, bx, by, badgeR, row.logo, row.ring || C.ink);
                    bindModel(bg, row, '1');
                });

                const maxLblR = rBadge - badgeR - 7.5;
                const placed = [];
                labels.sort((a, b) => a.idx - b.idx).forEach(lp => {
                    let rL = Math.min(lp.rO + 10.5, maxLblR);
                    let [lx, ly] = polar(cx, cy, rL, lp.aMid);
                    for (const prev of placed) {
                        if (Math.hypot(lx - prev.x, ly - prev.y) < 17) {
                            rL = Math.min(rL + 7.5, maxLblR + 1.5);
                            [lx, ly] = polar(cx, cy, rL, lp.aMid);
                        }
                    }
                    placed.push({ x: lx, y: ly });
                    text(svg, lx, ly + 4, String(Math.round(lp.val)), '', {
                        'text-anchor': 'middle', 'font-size': lp.isLeader ? '13.5px' : '12px',
                        'font-weight': lp.isLeader ? '700' : '500', fill: C.ink
                    });
                });

                if (isEmptySol) {
                    svgEl('rect', { x: cx - 42, y: cy - 11, width: 84, height: 22, rx: 11, fill: C.white, stroke: C.grid }, svg);
                    text(svg, cx, cy + 4, 'Issue only', 'chart-axis', { 'text-anchor': 'middle', 'font-size': '11px' });
                } else if (active === 'solution' && cat.name === 'Data') {
                    svgEl('rect', { x: cx - 32, y: cy - 11, width: 64, height: 22, rx: 11, fill: C.white, stroke: '#8F243B' }, svg);
                    text(svg, cx, cy + 4, '0%', 'chart-value', { 'text-anchor': 'middle', 'font-size': '12px', 'font-weight': '700', fill: '#8F243B' });
                }

                const nLbl = active === 'issue' ? cat.issueN : active === 'solution' ? cat.solN : `${cat.issueN}I · ${cat.solN}S`;
                text(svg, cx, cy + 142, `${cat.name} (${nLbl})`, '', {
                    'text-anchor': 'middle', 'font-size': '15px', 'font-weight': '600', fill: C.ink
                });
            });
            applyHighlight(null);
        }
        draw();
    }

    /* Analysis Fig. D — Four-quadrant Frontier Agent map & pass-vs-fail runtime. */
    function renderFrontierQuadrants(el) {
        const allRows = getLeaderboardRows();
        const times = getTrajectoryTimes();
        const traceStats = getTraceStatsByModel();
        if (!allRows.length) return;

        const modes = [
            { key: 'quad', label: 'Quadrants' },
            { key: 'passfail', label: 'Pass vs. fail runtime' }
        ];
        let active = 'quad';

        let bar = el.querySelector('.release-chart-tabs');
        if (!bar) {
            bar = document.createElement('div');
            bar.className = 'release-chart-tabs';
            el.prepend(bar);
        }
        bar.textContent = '';
        const group = document.createElement('div');
        group.className = 'release-tab-group';
        bar.append(group);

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
                draw();
            });
            buttons[m.key] = btn;
            group.appendChild(btn);
        });

        const quadOf = (mins, ov) => {
            if (mins <= 48 && ov >= 9.7) return { key: 'efficient', name: 'High-performing', color: '#4E9A7A' };
            if (mins > 48 && ov >= 9.7) return { key: 'diligent', name: 'Hard-working', color: '#5886B0' };
            if (mins > 48 && ov < 9.7) return { key: 'overthink', name: 'Overthinking', color: '#D97C5E' };
            return { key: 'underexp', name: 'Under-exploring', color: '#857F73' };
        };

        function draw() {
            hideTip(el);
            if (active === 'passfail') {
                const keep = new Set([
                    'Gemini-4-Neon', 'GPT-6.3-Astra', 'GPT-6.2-Astra', 'GPT-6.2-Sol',
                    'Claude-Fable-5.2', 'DeepSeek-V4.1-Flash-1214', 'Claude-Opus-5.5',
                    'MiniMax-M4', 'HY4', 'Grok-4.7'
                ]);
                const list = allRows
                    .filter(r => keep.has(r.model) && traceStats[r.model]?.passMin != null && traceStats[r.model]?.failMin != null)
                    .map(r => ({ row: r, p: traceStats[r.model].passMin, f: traceStats[r.model].failMin }));

                const W = 920, rowH = 33, topY = 40, x0 = 228, x1 = 830, maxM = 165;
                const H = topY + list.length * rowH + 34;
                const sx = v => x0 + (Math.min(v, maxM) / maxM) * (x1 - x0);
                const svg = make(el, W, H, 'Average runtime on passing vs. failing rollouts');
                const defs = svgEl('defs', {}, svg);

                svgEl('circle', { cx: x0 + 6, cy: 16, r: 5, fill: '#4E9A7A' }, svg);
                text(svg, x0 + 16, 20, 'Pass mean', 'chart-legend-text');
                svgEl('circle', { cx: x0 + 114, cy: 16, r: 5, fill: '#CF6552' }, svg);
                text(svg, x0 + 124, 20, 'Fail mean', 'chart-legend-text');

                [0, 30, 60, 90, 120, 150].forEach(t => {
                    svgEl('line', { x1: sx(t), y1: topY - 4, x2: sx(t), y2: H - 24, class: 'chart-grid', 'stroke-dasharray': t === 0 ? '' : '3 3' }, svg);
                    text(svg, sx(t), H - 8, `${t}m`, 'chart-axis', { 'text-anchor': 'middle' });
                });

                list.forEach(({ row, p, f }, i) => {
                    const y = topY + i * rowH + rowH / 2;
                    if (i > 0) svgEl('line', { x1: 16, y1: y - rowH / 2, x2: W - 16, y2: y - rowH / 2, stroke: '#e8eff2', 'stroke-width': 0.8 }, svg);
                    drawLogoBadge(svg, defs, 28, y, 9.5, row.logo, row.ring || C.ink);
                    text(svg, 45, y + 4, row.model, 'chart-label', { 'font-weight': '600', fill: C.ink, 'font-size': '12px' });

                    const xp = sx(p), xf = sx(f), diff = p - f;
                    svgEl('line', { x1: xp, y1: y, x2: xf, y2: y, stroke: diff >= 0 ? '#4E9A7A' : '#CF6552', 'stroke-width': 3.6, 'stroke-linecap': 'round', opacity: 0.55 }, svg);
                    svgEl('circle', { cx: xf, cy: y, r: 5, fill: '#CF6552', stroke: C.white, 'stroke-width': 1.2 }, svg);
                    svgEl('circle', { cx: xp, cy: y, r: 5.5, fill: '#4E9A7A', stroke: C.white, 'stroke-width': 1.2 }, svg);

                    text(svg, x1 + 12, y + 4, `${diff >= 0 ? '+' : ''}${diff.toFixed(0)}m`, 'chart-value', {
                        'font-size': '12px', 'font-weight': '700', fill: diff >= 0 ? '#4E9A7A' : '#CF6552'
                    });

                    const hit = svgEl('rect', { x: 16, y: y - rowH / 2, width: W - 32, height: rowH, fill: 'transparent' }, svg);
                    const onMove = ev => showTip(el, [row.model, `Pass mean ${p.toFixed(1)} min · Fail mean ${f.toFixed(1)} min`], ev);
                    hit.addEventListener('mouseenter', onMove);
                    hit.addEventListener('mousemove', onMove);
                    hit.addEventListener('mouseleave', () => hideTip(el));
                });
                return;
            }

            const points = allRows
                .map(row => times[row.model] ? { row, mins: times[row.model].minutes, samples: times[row.model].samples, st: traceStats[row.model]?.steps } : null)
                .filter(Boolean);

            const W = 940, H = 408;
            const x0 = 60, x1 = 910, yTop = 26, yBot = 342, plotW = x1 - x0, plotH = yBot - yTop;
            const sx = mins => x0 + ((Math.log(170) - Math.log(Math.min(Math.max(mins, 7), 170))) / (Math.log(170) - Math.log(7))) * plotW;
            const sy = val => yBot - Math.pow(Math.min(Math.max(val, 0), 54) / 54, 0.62) * plotH;
            const xSplit = sx(48), ySplit = sy(9.7);

            const svg = make(el, W, H, 'Four-quadrant comparison of frontier agents by wall-clock time and overall score');
            const defs = svgEl('defs', {}, svg);

            // Soft quadrant tints
            svgEl('rect', { x: x0, y: yTop, width: xSplit - x0, height: ySplit - yTop, fill: '#5886B0', opacity: 0.07 }, svg);
            svgEl('rect', { x: xSplit, y: yTop, width: x1 - xSplit, height: ySplit - yTop, fill: '#4E9A7A', opacity: 0.08 }, svg);
            svgEl('rect', { x: x0, y: ySplit, width: xSplit - x0, height: yBot - ySplit, fill: '#D97C5E', opacity: 0.08 }, svg);
            svgEl('rect', { x: xSplit, y: ySplit, width: x1 - xSplit, height: yBot - ySplit, fill: '#857F73', opacity: 0.07 }, svg);

            svgEl('line', { x1: xSplit, y1: yTop, x2: xSplit, y2: yBot, stroke: '#8f9ba3', 'stroke-width': 1.2, 'stroke-dasharray': '5 4' }, svg);
            svgEl('line', { x1: x0, y1: ySplit, x2: x1, y2: ySplit, stroke: '#8f9ba3', 'stroke-width': 1.2, 'stroke-dasharray': '5 4' }, svg);

            [0, 5, 10, 20, 30, 50].forEach(t => {
                svgEl('line', { x1: x0, y1: sy(t), x2: x1, y2: sy(t), class: 'chart-grid', 'stroke-dasharray': t === 0 ? '' : '2 4' }, svg);
                text(svg, x0 - 10, sy(t) + 4, `${t}%`, 'chart-axis', { 'text-anchor': 'end' });
            });
            [160, 80, 48, 20, 8].forEach(t => {
                svgEl('line', { x1: sx(t), y1: yTop, x2: sx(t), y2: yBot, stroke: '#e8eff2', 'stroke-width': 1, 'stroke-dasharray': '2 4' }, svg);
                text(svg, sx(t), yBot + 22, `${t} min`, 'chart-axis', { 'text-anchor': 'middle', 'font-weight': t === 48 ? '600' : '400' });
            });
            text(svg, (x0 + x1) / 2, H - 10, 'avg wall-clock per rollout (log scale · faster →)', 'chart-axis', { 'text-anchor': 'middle', 'font-weight': '600' });

            // Minimal corner quadrant names
            text(svg, x0 + 12, yTop + 20, 'Hard-working', '', { 'text-anchor': 'start', 'font-size': '13.5px', 'font-weight': '700', fill: '#5886B0' });
            text(svg, x1 - 12, yTop + 20, 'High-performing', '', { 'text-anchor': 'end', 'font-size': '13.5px', 'font-weight': '700', fill: '#4E9A7A' });
            text(svg, x0 + 12, yBot - 12, 'Overthinking', '', { 'text-anchor': 'start', 'font-size': '13.5px', 'font-weight': '700', fill: '#D97C5E' });
            text(svg, x1 - 12, yBot - 12, 'Under-exploring', '', { 'text-anchor': 'end', 'font-size': '13.5px', 'font-weight': '700', fill: '#7a756a' });

            const labelOff = {
                'Gemini-4-Neon': { dx: 0, dy: -20, anchor: 'middle' },
                'GPT-6.3-Astra': { dx: 0, dy: -20, anchor: 'middle' },
                'GPT-6.2-Astra': { dx: -18, dy: 4, anchor: 'end' },
                'GPT-6.2-Sol': { dx: -18, dy: 4, anchor: 'end' },
                'Claude-Fable-5.2': { dx: 0, dy: -19, anchor: 'middle' },
                'DeepSeek-V4.1-Flash-1214': { dx: 0, dy: -19, anchor: 'middle' },
                'Claude-Opus-5.5': { dx: 0, dy: -18, anchor: 'middle' },
                'DeepSeek-V4.1-Flash-1017': { dx: 0, dy: -18, anchor: 'middle' },
                'GLM-5.4': { dx: 16, dy: 4, anchor: 'start' },
                'MiniMax-M4': { dx: -16, dy: -4, anchor: 'end' },
                'HY4': { dx: 16, dy: 4, anchor: 'start' },
                'Qwen4-Max': { dx: 16, dy: 4, anchor: 'start' },
                'GLM-5.3': { dx: -16, dy: 4, anchor: 'end' },
                'Grok-4.7': { dx: 0, dy: 22, anchor: 'middle' },
                'Kimi-K3.1-Pro': { dx: 16, dy: 12, anchor: 'start' }
            };

            // Quadrant-clamped badge separation so close models (e.g. MM-M4 & HY4) never overlap
            const coords = points.map(p => ({
                ...p,
                q: quadOf(p.mins, p.row.overall),
                r: p.row.overall >= 15 ? 14 : 12,
                x: sx(p.mins),
                y: sy(p.row.overall)
            }));
            for (let round = 0; round < 48; round++) {
                let moved = false;
                for (let a = 0; a < coords.length; a++) {
                    for (let b = a + 1; b < coords.length; b++) {
                        const p = coords[a], q = coords[b];
                        const minD = p.r + q.r + 6;
                        const dx = q.x - p.x, dy = q.y - p.y;
                        const d = Math.hypot(dx, dy);
                        if (d >= minD) continue;
                        const push = (minD - d) / 2;
                        const nx = d > 0.01 ? dx / d : 0.7;
                        const ny = d > 0.01 ? dy / d : 0.7;
                        p.x -= nx * push; p.y -= ny * push;
                        q.x += nx * push; q.y += ny * push;
                        moved = true;
                    }
                }
                coords.forEach(p => {
                    const pad = p.r + 3;
                    const minX = p.mins <= 48 ? xSplit + pad : x0 + pad;
                    const maxX = p.mins <= 48 ? x1 - pad : xSplit - pad;
                    const minY = p.row.overall >= 9.7 ? yTop + pad : ySplit + pad;
                    const maxY = p.row.overall >= 9.7 ? ySplit - pad : yBot - pad;
                    p.x = Math.max(minX, Math.min(maxX, p.x));
                    p.y = Math.max(minY, Math.min(maxY, p.y));
                });
                if (!moved) break;
            }

            coords.forEach(p => {
                const g = drawLogoBadge(svg, defs, p.x, p.y, p.r, p.row.logo, p.q.color, { style: 'cursor: default;' });
                const lo = labelOff[p.row.model] || { dx: 0, dy: -18, anchor: 'middle' };
                text(g, p.x + lo.dx, p.y + lo.dy, p.row.short || p.row.model, 'chart-point-label', {
                    'text-anchor': lo.anchor, 'font-size': '11.5px', 'font-weight': p.row.overall >= 15 ? '700' : '500', fill: C.ink,
                    style: 'paint-order: stroke; stroke: #fbfaf8; stroke-width: 3.5px; stroke-linejoin: round;'
                });
                const onMove = ev => showTip(el, [
                    `${p.row.model} · ${p.q.name}`,
                    `Overall ${p.row.overall.toFixed(1)}% (Issue ${p.row.issue.toFixed(1)}% · Solution ${p.row.solution.toFixed(1)}%)`,
                    `${p.mins.toFixed(1)} min avg` + (p.st ? ` · ${p.st.toFixed(0)} steps` : '')
                ], ev);
                g.addEventListener('mouseenter', onMove);
                g.addEventListener('mousemove', onMove);
                g.addEventListener('mouseleave', () => hideTip(el));
            });
        }
        draw();
    }

    /* Conclusion Fig. — Top-10 complementarity chord wheel + Oracle coverage bars. */
    function renderComplementarity(el) {
        const W = 920, H = 430;
        const svg = make(el, W, H, 'Top 10 model co-solve overlap and cumulative union coverage across 95 tracked evaluations');
        const defs = svgEl('defs', {}, svg);

        const models = ANALYSIS_DATA.chordModels;
        const solved = ANALYSIS_DATA.chordSolved;
        const uniq = ANALYSIS_DATA.chordUnique;
        const mat = ANALYSIS_DATA.chordMatrix;

        // Left: Chord wheel centered at (236, 215)
        const cx = 236, cy = 215, rIn = 122, rOut = 136, rUnique = 142, rLogo = 166;
        const totW = solved.reduce((a, b) => a + b, 0);
        const gap = 0.055, avail = Math.PI * 2 - gap * models.length;
        let angle = -Math.PI / 2;
        const arcs = models.map((name, i) => {
            const meta = MODEL_META[name] || { short: name, logo: 'openai', petal: C.blue, ring: C.ink };
            const span = Math.max(0.14, (solved[i] / totW) * avail);
            const start = angle, end = angle + span;
            angle = end + gap;
            return { i, name, meta, solved: solved[i], unique: uniq[i], start, end };
        });
        const scale = (angle + Math.PI / 2) / (Math.PI * 2);
        arcs.forEach(a => {
            a.start = -Math.PI / 2 + (a.start + Math.PI / 2) / scale;
            a.end = -Math.PI / 2 + (a.end + Math.PI / 2) / scale;
            a.mid = (a.start + a.end) / 2;
        });

        const band = (r1, r2, a0, a1) => {
            const [x0, y0] = polar(cx, cy, r2, a0), [x1, y1] = polar(cx, cy, r2, a1);
            const [x2, y2] = polar(cx, cy, r1, a1), [x3, y3] = polar(cx, cy, r1, a0);
            const lg = (a1 - a0) > Math.PI ? 1 : 0;
            return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r2} ${r2} 0 ${lg} 1 ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} A ${r1} ${r1} 0 ${lg} 0 ${x3.toFixed(1)} ${y3.toFixed(1)} Z`;
        };

        const cursor = arcs.map(a => a.start);
        const rowSums = mat.map((r, i) => r.reduce((s, v, j) => s + (i === j ? 0 : v), 0) || 1);
        const chordEls = [];
        const arcEls = [];

        const setFocus = (iA, iB) => {
            if (iA == null) {
                chordEls.forEach(p => { p.style.opacity = '0.28'; });
                arcEls.forEach(g => { g.style.opacity = '1'; });
                return;
            }
            if (iB != null) {
                chordEls.forEach(p => { p.style.opacity = (Number(p.dataset.i) === iA && Number(p.dataset.j) === iB) ? '0.88' : '0.06'; });
                arcEls.forEach((g, k) => { g.style.opacity = (k === iA || k === iB) ? '1' : '0.22'; });
                return;
            }
            chordEls.forEach(p => { p.style.opacity = (Number(p.dataset.i) === iA || Number(p.dataset.j) === iA) ? '0.72' : '0.06'; });
            arcEls.forEach((g, k) => { g.style.opacity = k === iA ? '1' : '0.45'; });
        };

        for (let i = 0; i < arcs.length; i++) {
            for (let j = i + 1; j < arcs.length; j++) {
                const sh = mat[i][j];
                if (sh <= 0) continue;
                const spI = ((sh / rowSums[i]) * (arcs[i].end - arcs[i].start)) * 0.92;
                const spJ = ((sh / rowSums[j]) * (arcs[j].end - arcs[j].start)) * 0.92;
                const ia0 = cursor[i], ia1 = Math.min(cursor[i] + spI, arcs[i].end);
                const ja0 = cursor[j], ja1 = Math.min(cursor[j] + spJ, arcs[j].end);
                cursor[i] = ia1; cursor[j] = ja1;
                const [p1x, p1y] = polar(cx, cy, rIn - 2, ia0), [p2x, p2y] = polar(cx, cy, rIn - 2, ia1);
                const [p3x, p3y] = polar(cx, cy, rIn - 2, ja0), [p4x, p4y] = polar(cx, cy, rIn - 2, ja1);
                const d = `M ${p1x.toFixed(1)} ${p1y.toFixed(1)} A ${rIn - 2} ${rIn - 2} 0 0 1 ${p2x.toFixed(1)} ${p2y.toFixed(1)} Q ${cx} ${cy} ${p3x.toFixed(1)} ${p3y.toFixed(1)} A ${rIn - 2} ${rIn - 2} 0 0 1 ${p4x.toFixed(1)} ${p4y.toFixed(1)} Q ${cx} ${cy} ${p1x.toFixed(1)} ${p1y.toFixed(1)} Z`;
                const p = svgEl('path', { d, fill: arcs[i].meta.petal, opacity: 0.28, 'data-i': i, 'data-j': j, style: 'transition: opacity .15s ease; cursor: default;' }, svg);
                const un = solved[i] + solved[j] - sh;
                const onMove = ev => {
                    setFocus(i, j);
                    showTip(el, [`${arcs[i].name} × ${arcs[j].name}`, `Shared: ${sh} · Combined union: ${un} / 95`], ev);
                };
                p.addEventListener('mouseenter', onMove);
                p.addEventListener('mousemove', onMove);
                p.addEventListener('mouseleave', () => { setFocus(null, null); hideTip(el); });
                chordEls.push(p);
            }
        }

        arcs.forEach(a => {
            const g = svgEl('g', { style: 'transition: opacity .15s ease; cursor: default;' }, svg);
            svgEl('path', { d: band(rIn, rOut, a.start, a.end), fill: a.meta.petal }, g);
            if (a.unique > 0) {
                const uSp = Math.max(0.05, (a.unique / a.solved) * (a.end - a.start));
                svgEl('path', { d: band(rUnique, rUnique + 5, a.start, Math.min(a.start + uSp, a.end)), fill: '#D97706' }, g);
            }
            const [lx, ly] = polar(cx, cy, rLogo, a.mid);
            drawLogoBadge(g, defs, lx, ly, 12.5, a.meta.logo, a.meta.ring);
            const [tx, ty] = polar(cx, cy, rLogo + 22, a.mid);
            text(g, tx, ty + 4, a.meta.short, 'chart-axis', {
                'text-anchor': Math.abs(Math.cos(a.mid)) < 0.24 ? 'middle' : Math.cos(a.mid) >= 0 ? 'start' : 'end',
                'font-size': '11.5px', 'font-weight': '600', fill: C.ink
            });
            const onMove = ev => {
                setFocus(a.i, null);
                showTip(el, [a.name, `Solved ${a.solved} / 95 (${(a.solved / 95 * 100).toFixed(1)}%) · ${a.unique} unique`], ev);
            };
            g.addEventListener('mouseenter', onMove);
            g.addEventListener('mousemove', onMove);
            g.addEventListener('mouseleave', () => { setFocus(null, null); hideTip(el); });
            arcEls.push(g);
        });

        text(svg, cx, cy - 3, '75 / 95', '', { 'text-anchor': 'middle', 'font-size': '21px', 'font-weight': '700', fill: C.ink });
        text(svg, cx, cy + 16, '78.9% union', 'chart-axis', { 'text-anchor': 'middle', 'font-size': '11.5px' });

        // Right: Clean cumulative coverage bars (x: 506 .. 885)
        const bx = 506, bwMax = 296, by0 = 78, rowGap = 52;
        text(svg, bx, 46, 'Cumulative coverage', '', { 'font-size': '15px', 'font-weight': '600', fill: C.ink });

        ANALYSIS_DATA.oracleSteps.forEach((s, i) => {
            const y = by0 + i * rowGap;
            const pct = (s.val / 95) * 100;
            text(svg, bx, y, s.label, 'chart-label', { 'font-size': '12.5px', 'font-weight': i === 4 || i === 5 ? '700' : '500', fill: C.ink });
            text(svg, bx + bwMax + 72, y, `${s.val} (${pct.toFixed(1)}%)`, 'chart-value', {
                'text-anchor': 'end', 'font-size': '12px', 'font-weight': '600', fill: i === 5 ? '#8F243B' : C.ink
            });
            svgEl('rect', { x: bx, y: y + 8, width: bwMax + 72, height: 11, rx: 5.5, fill: '#ece9e2' }, svg);
            const bar = svgEl('rect', { x: bx, y: y + 8, width: (s.val / 95) * (bwMax + 72), height: 11, rx: 5.5, fill: s.color, class: 'chart-hbar' }, svg);
            animateMark(bar, 100 + i * 70, 'hbar');
        });
    }

    const renderers = {
        'fig-leaderboard': renderLeaderboard,
        'fig-composition': renderComposition,
        'fig-pipeline': renderPipeline,
        'fig-divergence': renderDivergence,
        'fig-false-healthy': renderFalseHealthy,
        'fig-categories': renderCategoryRoses,
        'fig-pareto': renderFrontierQuadrants,
        'fig-complementarity': renderComplementarity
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

    function initSourceNotes() {
        const pairs = [...document.querySelectorAll('.release-cite')].map(cite =>
            [cite, document.getElementById(cite.hash.slice(1))]
        ).filter(([, source]) => source);
        if (!pairs.length) return;

        let current;
        function highlight(pair) {
            if (current === pair) return;
            current?.forEach(el => el.classList.remove('is-current'));
            pair?.forEach(el => el.classList.add('is-current'));
            current = pair;
        }

        // Follow the reference closest to the reading line unless the reader picks one.
        function followScroll() {
            const focused = document.activeElement;
            if (current?.includes(focused)) {
                const box = focused.getBoundingClientRect();
                if (box.bottom > 96 && box.top < window.innerHeight) return;
            }
            const line = window.innerHeight * .4;
            let nearest, distance = line;
            for (const pair of pairs) {
                const offset = Math.abs(pair[0].getBoundingClientRect().top - line);
                if (offset < distance) {
                    distance = offset;
                    nearest = pair;
                }
            }
            highlight(nearest);
        }
        pairs.forEach(pair => {
            const [cite, source] = pair;
            const row = cite.closest('tr');
            row?.addEventListener('pointerenter', () => highlight(pair));
            pair.forEach(el => {
                el.addEventListener('pointerenter', () => highlight(pair));
                el.addEventListener('focus', () => highlight(pair));
            });
            cite.addEventListener('click', event => {
                if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
                event.preventDefault();
                source.focus({ preventScroll: true });
                const box = source.getBoundingClientRect();
                if (box.top < 96 || box.bottom > window.innerHeight) {
                    source.scrollIntoView({ block: 'center' });
                }
                highlight(pair);
            });
        });
        window.addEventListener('scroll', followScroll, { passive: true });
        window.addEventListener('resize', followScroll);
        followScroll();
    }

    function init() {
        initSourceNotes();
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
