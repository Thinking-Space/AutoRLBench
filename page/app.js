const TASKS = window.AUTORLBENCH_TASKS || [];

const TASK_CATEGORIES = [
    'Configuration',
    'Reward',
    'Data',
    'Environment',
    'Algorithm',
    'Infrastructure'
];

const CATEGORY_BLURBS = {
    Configuration: 'Bad hyperparameters and training settings.',
    Reward: 'Rewards that miss or punish the right behavior.',
    Data: 'Input, format, or distribution / difficulty issues.',
    Environment: 'Unstable or mis-specified training environments.',
    Algorithm: 'Algorithm design flaws, unstable updates, and exploration failures.',
    Infrastructure: 'Runtime, engine, and systems failures.'
};

// Tasks per category: the samples in task-data.js. Collection is ongoing.
const CATEGORY_COUNTS = Object.fromEntries(
    TASK_CATEGORIES.map(family => [family, TASKS.filter(task => task.family === family).length])
);

const LEADERBOARD_MODELS = [
    { model: 'Claude-Fable-5.2', agent: 'Claude Code', logo: 'anthropic' },
    { model: 'Claude-Opus-5.5', agent: 'Claude Code', logo: 'anthropic' },
    { model: 'Claude-Opus-5.6', agent: 'Claude Code', logo: 'anthropic' },
    { model: 'Claude-Sonnet-5.6', agent: 'Claude Code', logo: 'anthropic' },
    { model: 'GLM-5.3', agent: 'Claude Code', logo: 'glm' },
    { model: 'GLM-5.4', agent: 'Claude Code', logo: 'glm' },
    { model: 'Kimi-K3.1-Pro', agent: 'Claude Code', logo: 'kimi' },
    { model: 'Grok-4.7', agent: 'Grok Build', logo: 'xai' },
    { model: 'Qwen4-Max', agent: 'Qwen Code', logo: 'qwen' },
    { model: 'MiniMax-M4', agent: 'Minimax Code', logo: 'minimax' },
    { model: 'GPT-6.2-Astra', agent: 'Codex', logo: 'openai' },
    { model: 'GPT-6.2-Sol', agent: 'Codex', logo: 'openai' },
    { model: 'GPT-6.3-Astra', agent: 'Codex', logo: 'openai' },
    { model: 'DeepSeek-V4.1-Flash-1017', agent: 'DeepSeek Harness', logo: 'deepseek' },
    { model: 'DeepSeek-V4.1-Flash-1214', agent: 'DeepSeek Harness', logo: 'deepseek' },
    { model: 'HY4', agent: 'Claude Code', logo: 'hunyuan' },
    { model: 'Gemini-4-Neon', agent: 'Antigravity', logo: 'googlegemini' },
    { model: 'Gemini-4-Carbon', agent: 'Antigravity', logo: 'googlegemini' },
    { model: 'Gemini-Helium', agent: 'Antigravity', logo: 'googlegemini' }
];

// Published from the frozen Issue v2 evaluation and the selected held-out
// aggregates, with existing hacking exclusions. Do not fall back to legacy scores.
function leaderboardResults() {
    return (window.AUTORLBENCH_RESULTS?.leaderboard || []).map(result => ({
        ...LEADERBOARD_MODELS.find(model => model.model === result.model),
        ...result,
        issue: 100 * result.issue,
        solution: 100 * result.solution,
        overall: 100 * result.overall,
        issue_se: 100 * (result.issue_se || 0),
        solution_se: 100 * (result.solution_se || 0),
        overall_se: 100 * (result.overall_se || 0),
        passed: result.issue_pass + result.solution_pass,
        total: result.issue_tasks + result.solution_tasks
    }));
}

function tasksForFamily(family) {
    return TASKS.filter(task => task.family === family);
}

function renderCategoryStrip() {
    const mount = document.getElementById('category-strip');
    if (!mount) return;

    const categoryCount = document.getElementById('category-count');
    const activeCount = document.getElementById('active-task-count');
    if (categoryCount) categoryCount.textContent = String(TASK_CATEGORIES.length);
    if (activeCount) activeCount.textContent = String(window.AUTORLBENCH_RESULTS.metadata.issue_tasks); // total tasks in the benchmark; only one sample per category is listed below
    const heroTasks = document.getElementById('hero-task-count');
    if (heroTasks) heroTasks.textContent = String(TASKS.length);

    mount.innerHTML = TASK_CATEGORIES.map((family, index) => {
        const count = CATEGORY_COUNTS[family] || 0; void count; // kept for leaderboard use
        return `
            <div class="cat-card">
                <div class="cat-card-inner">
                    <div class="cat-card-face cat-card-front">
                        <img src="images/domain-${family.toLowerCase()}.png" alt="" loading="lazy">
                        <span class="cat-card-label">${family}</span>
                    </div>
                    <div class="cat-card-face cat-card-back">
                        <span class="cat-card-label">${family}</span>
                        <span class="cat-card-blurb">${CATEGORY_BLURBS[family] || ''}</span>
                    </div>
                </div>
            </div>
        `;
    }).join('');

    // Duplicate cards for seamless infinite scroll
    mount.innerHTML += mount.innerHTML;
    startCategoryScroll(mount);
}

function startCategoryScroll(track) {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;
    let raf, last = null, offset = 0;
    const speed = 0.025; // px per ms — very slow, adjustable
    function step(ts) {
        if (last !== null) offset += speed * (ts - last);
        last = ts;
        const halfW = track.scrollWidth / 2;
        if (offset >= halfW) offset -= halfW;
        track.style.transform = `translateX(-${offset}px)`;
        raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    // Pause on hover/focus
    track.closest('.category-strip-wrap').addEventListener('mouseenter', () => cancelAnimationFrame(raf));
    track.closest('.category-strip-wrap').addEventListener('mouseleave', () => { last = null; raf = requestAnimationFrame(step); });
}

function renderInstitutionStrip() {
    const mount = document.getElementById('institution-strip');
    if (!mount || typeof INSTITUTIONS === 'undefined') return;
    const logos = typeof INSTITUTION_LOGOS !== 'undefined' ? INSTITUTION_LOGOS : {};
    mount.innerHTML = INSTITUTIONS.map(name => {
        const cell = logos[name];
        const logo = cell !== undefined
            ? `<span class="inst-chip-logo" style="--cell:${cell}"></span>`
            : '';
        return `<span class="inst-chip">${logo}<span class="inst-chip-name">${name}</span></span>`;
    }).join('');
    // Duplicate content for a seamless loop, then scroll the other way.
    mount.innerHTML += mount.innerHTML;
    startInstitutionScroll(mount);
}

function startInstitutionScroll(track) {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;
    let raf, last = null, offset = 0;
    const speed = 0.018; // px per ms — slightly slower than the category strip
    function step(ts) {
        if (last !== null) offset += speed * (ts - last);
        last = ts;
        const halfW = track.scrollWidth / 2;
        if (halfW <= 0) return;
        if (offset >= halfW) offset -= halfW;
        // Rightward: slide from -halfW toward 0; at the wrap point the
        // duplicated half is pixel-identical, so the loop is seamless.
        track.style.transform = `translateX(${offset - halfW}px)`;
        raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    const wrap = track.closest('.institution-strip-wrap');
    wrap.addEventListener('mouseenter', () => cancelAnimationFrame(raf));
    wrap.addEventListener('mouseleave', () => { last = null; raf = requestAnimationFrame(step); });
}

function renderTaskCatalog() {
    const mount = document.getElementById('sample-cards');
    if (!mount) return;
    // Archived showcase entries for families that no longer have live tasks.
    // They keep the homepage grid visually complete without linking anywhere.
    const ARCHIVED = {
        'Environment': {
            title: 'Zero query vector in retrieval',
            brief: "The retriever's query vector is all zeros, so every query gets the same documents."
        }
    };
    mount.innerHTML = TASK_CATEGORIES.map(family => {
        const img = `images/task-${family.toLowerCase()}.jpeg`;
        const task = tasksForFamily(family)[0];
        if (task) {
            return `
                <div class="task-card">
                    <div class="task-card-image">
                        <img src="${img}" alt="${family} task illustration" loading="lazy">
                    </div>
                    <div class="task-card-body">
                        <h3>${task.title}</h3>
                        <span class="task-tag">${family}</span>
                        <p>${task.brief || task.issue}</p>
                    </div>
                </div>
            `;
        }
        const archived = ARCHIVED[family];
        if (archived) {
            return `
                <div class="task-card">
                    <div class="task-card-image">
                        <img src="${img}" alt="${family} task illustration" loading="lazy">
                    </div>
                    <div class="task-card-body">
                        <h3>${archived.title}</h3>
                        <span class="task-tag">${family}</span>
                        <p>${archived.brief}</p>
                    </div>
                </div>
            `;
        }
        return `
            <div class="task-card is-empty">
                <span class="task-tag">${family}</span>
                <h3>Sample coming soon</h3>
            </div>
        `;
    }).join('');
}

const MEDALS = { 1: '🥇', 2: '🥈', 3: '🥉' };

function sortedLeaderboardRows() {
    return leaderboardResults()
        .map((result, index) => {
            const overall = result.overall;
            return { ...result, overall, rankKey: overall.toFixed(1), index };
        })
        .sort((a, b) => Number(b.rankKey) - Number(a.rankKey) || a.index - b.index);
}

function renderLeaderboard() {
    const mount = document.querySelector('.leaderboard-list');
    if (!mount) return;
    const rows = sortedLeaderboardRows();
    if (!rows.length) {
        mount.innerHTML = '<tr><td colspan="7">Latest results could not be loaded. Please reload the page.</td></tr>';
        return;
    }
    let displayedRank = 0;
    let prevScore = null;
    let prevRank = 0;
    mount.innerHTML = rows.map((result, position) => {
        if (result.rankKey !== prevScore) {
            displayedRank = position + 1;
            prevRank = displayedRank;
            prevScore = result.rankKey;
        } else {
            displayedRank = prevRank;
        }
        return `
            <tr class="lb-tr">
                <td class="lb-cell-rank">
                    ${MEDALS[displayedRank]
                        ? `<span class="lb-rank is-medal" role="img" aria-label="Rank ${displayedRank}">${MEDALS[displayedRank]}</span>`
                        : `<span class="lb-rank">${displayedRank}</span>`}
                </td>
                <td class="lb-model-cell"><img class="lb-model-logo" src="images/logos/${result.logo}.png" alt="" width="18" height="18" loading="lazy"><span class="lb-model-name">${result.model}</span></td>
                <td class="lb-cell-agent"><span class="lb-agent-name">${result.agent}</span></td>
                <td class="lb-cell-effort"><span class="lb-max-tag">MAX</span></td>
                <td class="lb-cell-score"><span class="lb-score-value">${result.issue.toFixed(1)} %</span></td>
                <td class="lb-cell-score"><span class="lb-score-value">${result.solution_tasks ? result.solution.toFixed(1) + ' %' : '—'}</span></td>
                <td class="lb-cell-score"><span class="lb-score-value is-avg">${result.overall.toFixed(1)} %</span></td>
            </tr>
        `}).join('');
}

// Organization palette for the leaderboard score chart. Colors follow the
// company of each model (matching the reference chart), so bars keep their
// color when scores or ranks change.
const MODEL_ORGS = {
    anthropic: { name: 'Anthropic', color: '#BA5B3C' },
    openai: { name: 'OpenAI', color: '#000000' },
    googlegemini: { name: 'Google', color: '#1771E8' },
    kimi: { name: 'Moonshot AI', color: '#002F5B' },
    xai: { name: 'xAI', color: '#636363' },
    glm: { name: 'Zhipu AI', color: '#141618' },
    deepseek: { name: 'DeepSeek', color: '#3042D3' },
    qwen: { name: 'Alibaba Qwen', color: '#615CED' },
    minimax: { name: 'MiniMax', color: '#E73562' },
    hunyuan: { name: 'Tencent Hunyuan', color: '#00A3E0' }
};

const CHART_NS = 'http://www.w3.org/2000/svg';

function svgNode(tag, attrs, parent) {
    const node = document.createElementNS(CHART_NS, tag);
    if (attrs) Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (parent) parent.appendChild(node);
    return node;
}

function showLeaderboardTip(mount, row, org, ev) {
    let tip = mount.querySelector('.chart-bar-tip');
    if (!tip) {
        tip = document.createElement('div');
        tip.className = 'chart-bar-tip';
        tip.setAttribute('role', 'tooltip');
        mount.appendChild(tip);
    }
    tip.textContent = '';
    const title = document.createElement('strong');
    title.textContent = row.model;
    const meta = document.createElement('span');
    meta.textContent = `${org.name} · ${row.agent}`;
    const withSe = (value, se) => se > 0 ? `${value.toFixed(1)}% ± ${se.toFixed(1)}` : `${value.toFixed(1)}%`;
    const overall = document.createElement('span');
    overall.textContent = `Overall avg@3 ${withSe(row.overall, row.overall_se)} · pass@3 ${row.passed}/${row.total} tasks`;
    const levels = document.createElement('span');
    levels.textContent = `Issue avg@3 ${withSe(row.issue, row.issue_se)} · Solution avg@3 ${row.solution_tasks ? withSe(row.solution, row.solution_se) : '—'}`;
    tip.append(title, meta, overall, levels);
    tip.setAttribute('aria-hidden', 'false');
    tip.classList.add('is-open');
    const box = mount.getBoundingClientRect();
    const tx = ev.clientX - box.left + mount.scrollLeft;
    const ty = ev.clientY - box.top + mount.scrollTop;
    const maxLeft = mount.scrollWidth - tip.offsetWidth - 8;
    tip.style.left = Math.min(Math.max(tx + 14, 6), Math.max(maxLeft, 6)) + 'px';
    tip.style.top = Math.max(ty - tip.offsetHeight - 12, 4) + 'px';
}

function hideLeaderboardTip(mount) {
    const tip = mount.querySelector('.chart-bar-tip');
    if (tip) {
        tip.classList.remove('is-open');
        tip.setAttribute('aria-hidden', 'true');
    }
}

function renderLeaderboardChart() {
    const mount = document.getElementById('leaderboard-chart');
    if (!mount) return;
    const rows = sortedLeaderboardRows();
    if (!rows.length) return;

    const W = 1000, H = 456;
    const x0 = 84, x1 = 980, plotTop = 42, yBase = 296;
    const plotW = x1 - x0, plotH = yBase - plotTop, maxScore = 60;
    const y = value => yBase - (value / maxScore) * plotH;
    const step = plotW / rows.length;
    const barWidth = Math.min(step * 0.56, 48);
    mount.textContent = '';
    const chartLabel = 'Overall pass rate by model: ' + rows.map(row => `${row.model} ${row.overall.toFixed(1)}%`).join(', ');
    mount.setAttribute('aria-label', chartLabel);

    const svg = svgNode('svg', {
        viewBox: `0 0 ${W} ${H}`,
        role: 'img',
        'aria-label': chartLabel,
        preserveAspectRatio: 'xMidYMid meet'
    }, mount);

    [0, 10, 20, 30, 40, 50, 60].forEach(tick => {
        svgNode('line', { x1: x0, y1: y(tick), x2: x1, y2: y(tick), class: 'lb-chart-grid' }, svg);
        const label = svgNode('text', { x: x0 - 12, y: y(tick) + 4, class: 'lb-chart-axis', 'text-anchor': 'end' }, svg);
        label.textContent = String(tick);
    });
    svgNode('line', { x1: x0, y1: yBase, x2: x1, y2: yBase, class: 'lb-chart-axis-line' }, svg);

    rows.forEach((row, i) => {
        const org = MODEL_ORGS[row.logo] || { name: row.logo || 'Other', color: '#243447' };
        const cx = x0 + step * (i + 0.5);
        const bx = cx - barWidth / 2;
        const by = y(row.overall);
        const delay = 80 + i * 70;

        const col = svgNode('g', { class: 'lb-chart-col' }, svg);

        const bh = Math.max(yBase - by, 0.5);
        const radius = Math.min(4, barWidth / 2, bh / 2);
        const bar = svgNode('path', {
            d: `M ${bx} ${yBase} L ${bx} ${by + radius} Q ${bx} ${by} ${bx + radius} ${by}`
                + ` L ${bx + barWidth - radius} ${by} Q ${bx + barWidth} ${by} ${bx + barWidth} ${by + radius}`
                + ` L ${bx + barWidth} ${yBase} Z`,
            fill: org.color, class: 'lb-chart-bar'
        }, col);
        bar.style.setProperty('--delay', `${delay}ms`);

        // Error bars: +/-1 standard error of the mean across the task scores.
        const se = row.overall_se || 0;
        const yHi = y(Math.min(row.overall + se, maxScore));
        const yLo = Math.min(y(Math.max(row.overall - se, 0)), yBase);
        if (se > 0) {
            const cap = Math.min(6, barWidth * 0.28);
            // White halo only under the bottom cap (the part inside the colored bar);
            // the vertical stem and top cap sit on the page background and need none.
            const halo = svgNode('g', { class: 'lb-chart-err-halo lb-chart-fade' }, col);
            const err = svgNode('g', { class: 'lb-chart-err lb-chart-fade' }, col);
            halo.style.setProperty('--delay', `${delay + 260}ms`);
            err.style.setProperty('--delay', `${delay + 260}ms`);
            svgNode('line', { x1: cx - cap, y1: yLo, x2: cx + cap, y2: yLo }, halo);
            svgNode('line', { x1: cx, y1: yHi, x2: cx, y2: yLo }, err);
            svgNode('line', { x1: cx - cap, y1: yHi, x2: cx + cap, y2: yHi }, err);
            svgNode('line', { x1: cx - cap, y1: yLo, x2: cx + cap, y2: yLo }, err);
        }

        const value = svgNode('text', {
            x: cx, y: yHi - 10, class: 'lb-chart-value lb-chart-fade', 'text-anchor': 'middle'
        }, col);
        value.style.setProperty('--delay', `${delay + 220}ms`);
        value.textContent = row.overall.toFixed(1);

        const logo = svgNode('image', {
            x: cx - 11, y: yBase + 14, width: 22, height: 22,
            href: `images/logos/${row.logo}.png`, preserveAspectRatio: 'xMidYMid meet',
            class: 'lb-chart-logo'
        }, col);
        logo.style.setProperty('--delay', `${delay + 80}ms`);

        const anchorY = yBase + 48;
        const label = svgNode('text', {
            x: cx, y: anchorY, class: 'lb-chart-x-label', 'text-anchor': 'end',
            transform: `rotate(-45 ${cx} ${anchorY})`
        }, col);
        const modelText = document.createElementNS(CHART_NS, 'tspan');
        modelText.setAttribute('x', cx);
        modelText.textContent = row.model;
        const agentText = document.createElementNS(CHART_NS, 'tspan');
        agentText.setAttribute('x', cx);
        agentText.setAttribute('dy', '13');
        agentText.setAttribute('class', 'lb-chart-x-agent');
        agentText.textContent = `(${row.agent})`;
        label.append(modelText, agentText);

        const hit = svgNode('rect', {
            x: x0 + step * i, y: plotTop, width: step, height: plotH,
            fill: 'transparent', class: 'lb-chart-hit'
        }, col);
        const title = svgNode('title', {}, hit);
        title.textContent = `${row.model} — ${row.overall.toFixed(1)}% overall`;
        const show = ev => showLeaderboardTip(mount, row, org, ev);
        hit.addEventListener('mouseenter', show);
        hit.addEventListener('mousemove', show);
        hit.addEventListener('mouseleave', () => hideLeaderboardTip(mount));
    });
}


function trajectoryTimeStats() {
    const runs = (window.AUTORLBENCH_RUNS || []).concat(window.AUTORLBENCH_RETRY_RUNS || []);
    const acc = {};
    runs.forEach(run => {
        if (!run.model || !(run.durationMs > 0)) return;
        const entry = acc[run.model] || (acc[run.model] = { total: 0, count: 0 });
        entry.total += run.durationMs;
        entry.count += 1;
    });
    const stats = {};
    Object.entries(acc).forEach(([model, entry]) => {
        stats[model] = { minutes: entry.total / entry.count / 60000, samples: entry.count, sampleLabel: 'trajectories' };
    });
    return stats;
}

function showParetoTip(mount, row, time, ev) {
    let tip = mount.querySelector('.chart-bar-tip');
    if (!tip) {
        tip = document.createElement('div');
        tip.className = 'chart-bar-tip';
        tip.setAttribute('role', 'tooltip');
        mount.appendChild(tip);
    }
    tip.textContent = '';
    const org = MODEL_ORGS[row.logo] || { name: row.logo || 'Other' };
    const title = document.createElement('strong');
    title.textContent = row.model;
    const meta = document.createElement('span');
    meta.textContent = `${org.name} · ${row.agent}`;
    const scores = document.createElement('span');
    scores.textContent = `Overall ${row.overall.toFixed(1)}% · Issue ${row.issue.toFixed(1)}% · Solution ${row.solution_tasks ? row.solution.toFixed(1) + '%' : '—'}`;
    const timing = document.createElement('span');
    timing.textContent = `Avg wall-clock ${time.minutes.toFixed(1)} min · ${time.samples} ${time.sampleLabel}`;
    tip.append(title, meta, scores, timing);
    tip.setAttribute('aria-hidden', 'false');
    tip.classList.add('is-open');
    const box = mount.getBoundingClientRect();
    const tx = ev.clientX - box.left + mount.scrollLeft;
    const ty = ev.clientY - box.top + mount.scrollTop;
    const maxLeft = mount.scrollWidth - tip.offsetWidth - 8;
    tip.style.left = Math.min(Math.max(tx + 14, 6), Math.max(maxLeft, 6)) + 'px';
    tip.style.top = Math.max(ty - tip.offsetHeight - 12, 4) + 'px';
}

function renderLeaderboardParetoChart() {
    const mount = document.getElementById('leaderboard-pareto');
    if (!mount) return;
    const rows = sortedLeaderboardRows();
    if (!rows.length) return;
    const timeStats = trajectoryTimeStats();
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const modes = [
        { key: 'overall', label: 'Overall Pass', field: 'overall', axis: 'overall pass rate' },
        { key: 'issue', label: 'Issue Pass', field: 'issue', axis: 'issue pass rate' },
        { key: 'solution', label: 'Solution Pass', field: 'solution', axis: 'solution pass rate' }
    ];
    const state = { mode: 'overall' };

    mount.textContent = '';
    const toolbar = document.createElement('div');
    toolbar.className = 'lb-pareto-toolbar';
    const tabs = document.createElement('div');
    tabs.className = 'lb-pareto-tabs';
    const tabButtons = {};
    modes.forEach(mode => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'lb-pareto-tab' + (mode.key === state.mode ? ' is-active' : '');
        button.textContent = mode.label;
        button.dataset.mode = mode.key;
        button.addEventListener('click', () => {
            if (state.mode === mode.key) return;
            state.mode = mode.key;
            Object.entries(tabButtons).forEach(([key, node]) => node.classList.toggle('is-active', key === state.mode));
            redraw(true);
        });
        tabButtons[mode.key] = button;
        tabs.appendChild(button);
    });
    const count = document.createElement('span');
    count.className = 'lb-pareto-count';
    toolbar.append(tabs, count);
    mount.append(toolbar);
    const plot = document.createElement('div');
    plot.className = 'lb-score-chart lb-pareto-plot';
    mount.appendChild(plot);

    function redraw(animate) {
        hideLeaderboardTip(plot);
        plot.querySelectorAll('svg').forEach(node => node.remove());
        const mode = modes.find(item => item.key === state.mode);
        const valueOf = row => {
            if (mode.field === 'solution') return row.solution_tasks ? row.solution : null;
            return row[mode.field];
        };
        const points = rows
            .map(row => {
                const value = valueOf(row);
                const time = timeStats[row.model];
                if (value == null || !time) return null;
                return { row, value, time };
            })
            .filter(Boolean);
        count.textContent = `Models (${points.length}/${rows.length})`;

        const W = 1000, H = 540;
        const plotLeft = 66, plotRight = 974, plotTop = 28, plotBottom = 430;
        const plotW = plotRight - plotLeft, plotH = plotBottom - plotTop;
        const maxScore = 60;
        const xTicks = [
            { time: 80, x: plotLeft },
            // Keep the 40 min gridline as a quiet reference without a label.
            { time: 40, x: plotLeft + plotW * 0.14, label: false },
            { time: 20, x: plotLeft + plotW * 0.28 },
            { time: 10, x: plotRight }
        ];
        const xTime = minutes => {
            const t = Math.min(Math.max(minutes, 10), 80);
            for (let i = 0; i < xTicks.length - 1; i++) {
                const left = xTicks[i], right = xTicks[i + 1];
                if (t <= left.time && t >= right.time) {
                    const frac = (Math.log(left.time) - Math.log(t)) / (Math.log(left.time) - Math.log(right.time));
                    return left.x + frac * (right.x - left.x);
                }
            }
            return t >= 80 ? xTicks[0].x : xTicks[xTicks.length - 1].x;
        };
        const yScore = value => plotBottom - (Math.max(0, Math.min(value, maxScore)) / maxScore) * plotH;
        const labelText = `Pareto frontier, ${mode.axis}: ` + points.slice().sort((a, b) => b.value - a.value)
            .map(point => `${point.row.model} ${point.value.toFixed(1)}% at ${point.time.minutes.toFixed(1)} min`).join(', ');
        plot.setAttribute('aria-label', labelText);
        const svg = svgNode('svg', {
            viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': labelText,
            preserveAspectRatio: 'xMidYMid meet'
        }, plot);

        [0, 10, 20, 30, 40, 50, 60].forEach(tick => {
            svgNode('line', { x1: plotLeft, y1: yScore(tick), x2: plotRight, y2: yScore(tick), class: 'lb-chart-grid' }, svg);
            const label = svgNode('text', { x: plotLeft - 12, y: yScore(tick) + 4, class: 'lb-chart-axis', 'text-anchor': 'end' }, svg);
            label.textContent = `${tick}%`;
        });
        xTicks.forEach(tick => {
            const xx = tick.x;
            svgNode('line', { x1: xx, y1: plotTop, x2: xx, y2: plotBottom, class: 'lb-pareto-grid-v' }, svg);
            if (tick.label === false) return;
            svgNode('line', { x1: xx, y1: plotBottom, x2: xx, y2: plotBottom + 6, class: 'lb-pareto-tick' }, svg);
            const label = svgNode('text', { x: xx, y: plotBottom + 42, class: 'lb-chart-axis', 'text-anchor': 'middle' }, svg);
            label.textContent = `${tick.time} min`;
        });
        svgNode('line', { x1: plotLeft, y1: plotTop, x2: plotLeft, y2: plotBottom, class: 'lb-chart-axis-line' }, svg);
        svgNode('line', { x1: plotLeft, y1: plotBottom, x2: plotRight, y2: plotBottom, class: 'lb-chart-axis-line' }, svg);
        const yTitle = svgNode('text', {
            x: 18, y: plotTop + plotH / 2, class: 'lb-pareto-axis-title', 'text-anchor': 'middle',
            transform: `rotate(-90 18 ${plotTop + plotH / 2})`
        }, svg);
        yTitle.textContent = mode.axis;
        const xTitle = svgNode('text', {
            x: (plotLeft + plotRight) / 2, y: plotBottom + 72, class: 'lb-pareto-axis-title', 'text-anchor': 'middle'
        }, svg);
        xTitle.textContent = 'avg agent wall-clock per rollout (log)';

        if (!points.length) {
            const empty = svgNode('text', {
                x: (plotLeft + plotRight) / 2, y: (plotTop + plotBottom) / 2, class: 'lb-pareto-empty', 'text-anchor': 'middle'
            }, svg);
            empty.textContent = 'No models selected';
        } else {
            const mean = points.reduce((sum, point) => sum + point.value, 0) / points.length;
            const meanLine = svgNode('line', {
                x1: plotLeft, y1: yScore(mean), x2: plotRight, y2: yScore(mean),
                class: 'lb-pareto-fleet lb-chart-fade'
            }, svg);
            meanLine.style.setProperty('--delay', '140ms');
            const meanLabel = svgNode('text', {
                x: plotRight - 4, y: yScore(mean) - 6, class: 'lb-pareto-fleet-label lb-chart-fade', 'text-anchor': 'end'
            }, svg);
            meanLabel.style.setProperty('--delay', '180ms');
            meanLabel.textContent = `mean ${mean.toFixed(1)}%`;

            const frontier = points.filter(point => !points.some(other => other !== point
                && other.time.minutes <= point.time.minutes && other.value >= point.value
                && (other.time.minutes < point.time.minutes || other.value > point.value)))
                .sort((a, b) => b.time.minutes - a.time.minutes);
            if (frontier.length >= 2) {
                const d = frontier.map((point, index) => `${index ? 'L' : 'M'}${xTime(point.time.minutes).toFixed(1)},${yScore(point.value).toFixed(1)}`).join(' ');
                const halo = svgNode('path', { d, class: 'lb-pareto-frontier-halo lb-chart-fade' }, svg);
                halo.style.setProperty('--delay', '220ms');
                const path = svgNode('path', { d, class: 'lb-pareto-frontier' }, svg);
                path.style.setProperty('--delay', '280ms');
            }

            const coords = points.map(point => ({ ...point, x: xTime(point.time.minutes), y: yScore(point.value) }));
            const logoSize = 20, badgeSize = 26, badgeRadius = badgeSize / 2;
            for (let round = 0; round < 28; round++) {
                let moved = false;
                for (let a = 0; a < coords.length; a++) {
                    for (let b = a + 1; b < coords.length; b++) {
                        const p = coords[a], q = coords[b];
                        const dx = q.x - p.x, dy = q.y - p.y;
                        if (Math.abs(dx) >= badgeSize || Math.abs(dy) >= badgeSize) continue;
                        const gapX = (badgeSize - Math.abs(dx)) / 2;
                        const gapY = (badgeSize - Math.abs(dy)) / 2;
                        if (gapX <= gapY) {
                            const s = dx >= 0 ? 1 : -1;
                            p.x -= s * gapX; q.x += s * gapX;
                        } else {
                            const s = dy >= 0 ? 1 : -1;
                            p.y -= s * gapY; q.y += s * gapY;
                        }
                        moved = true;
                    }
                }
                coords.forEach(point => {
                    point.x = Math.max(plotLeft + badgeRadius + 1, Math.min(plotRight - badgeRadius - 1, point.x));
                    point.y = Math.max(plotTop + badgeRadius + 1, Math.min(plotBottom - badgeRadius - 1, point.y));
                });
                if (!moved) break;
            }
            const logoBoxes = coords.map(point => ({ x: point.x - badgeRadius - 1, y: point.y - badgeRadius - 1, w: badgeSize + 2, h: badgeSize + 2 }));
            const placed = [];
            const intersects = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
            const labelBottom = plotBottom - 2;
            const insidePlot = box => box.x >= plotLeft + 2 && box.x + box.w <= plotRight - 2 && box.y >= plotTop + 2 && box.y + box.h <= labelBottom;
            const measureCanvas = document.createElement('canvas');
            const measureCtx = measureCanvas.getContext('2d');
            const labelWidth = text => {
                let measured = 0;
                if (measureCtx) {
                    measureCtx.font = "500 12px -apple-system, BlinkMacSystemFont, 'Inter', sans-serif";
                    measured = measureCtx.measureText(text).width;
                }
                return Math.max(32, Math.ceil(text.length * 6.5 + 4), Math.ceil(measured) + 3);
            };
            [...coords].sort((a, b) => b.y - a.y || a.x - b.x).forEach(point => {
                const w = Math.max(32, labelWidth(point.row.model)), h = 15;
                const gap = badgeRadius + 4;
                const make = (lx, ly, anchor) => ({
                    lx, ly, anchor,
                    box: { x: anchor === 'start' ? lx : anchor === 'end' ? lx - w : lx - w / 2, y: ly - 11, w, h }
                });
                const yOffsets = [4, -badgeRadius - 5, badgeRadius + 13, -badgeRadius - 21, badgeRadius + 29, -badgeRadius - 37, badgeRadius + 45];
                const xStartOffsets = [gap, gap + 36, gap + 78, gap + 124, gap + 172];
                const candidates = [];
                xStartOffsets.forEach(dx => yOffsets.forEach(dy => candidates.push(make(point.x + dx, point.y + dy, 'start'))));
                xStartOffsets.forEach(dx => yOffsets.forEach(dy => candidates.push(make(point.x - dx, point.y + dy, 'end'))));
                [0, 36, -36, 78, -78].forEach(dx => yOffsets.forEach(dy => candidates.push(make(point.x + dx, point.y + dy, 'middle'))));
                const hits = box => {
                    const logoHits = logoBoxes.filter(other => intersects(box, other)).length;
                    const labelHits = placed.filter(other => intersects(box, other)).length;
                    return { total: logoHits + labelHits, cost: logoHits * 3 + labelHits };
                };
                const distance = box => {
                    const dx = Math.max(box.x - point.x, 0, point.x - (box.x + box.w));
                    const dy = Math.max(box.y - point.y, 0, point.y - (box.y + box.h));
                    return Math.hypot(dx, dy);
                };
                const rank = candidate => {
                    const h = hits(candidate.box);
                    return (insidePlot(candidate.box) ? 0 : 1e6) + h.total * 1e4 + h.cost * 100 + distance(candidate.box);
                };
                const spot = candidates.slice().sort((a, b) => rank(a) - rank(b))[0];
                placed.push(spot.box);
                point.labelX = spot.lx; point.labelY = spot.ly; point.anchor = spot.anchor;
                const bx = Math.max(spot.box.x, Math.min(point.x, spot.box.x + spot.box.w));
                const by = Math.max(spot.box.y, Math.min(point.y, spot.box.y + spot.box.h));
                const dist = Math.hypot(bx - point.x, by - point.y);
                if (dist > badgeRadius + 5) {
                    point.leader = {
                        x1: point.x + (bx - point.x) / dist * (badgeRadius + 1),
                        y1: point.y + (by - point.y) / dist * (badgeRadius + 1),
                        x2: bx, y2: by
                    };
                }
            });
            coords.forEach((point, index) => {
                const delay = 80 + index * 55;
                const group = svgNode('g', { class: 'lb-pareto-point' }, svg);
                const badge = svgNode('circle', {
                    cx: point.x, cy: point.y, r: badgeRadius, class: 'lb-pareto-badge lb-chart-fade'
                }, group);
                badge.style.setProperty('--delay', `${delay}ms`);
                const logo = svgNode('image', {
                    x: point.x - logoSize / 2, y: point.y - logoSize / 2, width: logoSize, height: logoSize,
                    href: `images/logos/${point.row.logo}.png`, preserveAspectRatio: 'xMidYMid meet',
                    class: 'lb-chart-logo'
                }, group);
                logo.style.setProperty('--delay', `${delay}ms`);
                const label = svgNode('text', {
                    x: point.labelX, y: point.labelY, class: 'lb-pareto-point-label lb-chart-fade',
                    'text-anchor': point.anchor
                }, group);
                label.style.setProperty('--delay', `${delay + 160}ms`);
                label.textContent = point.row.model;
                const hit = svgNode('circle', {
                    cx: point.x, cy: point.y, r: badgeRadius + 3, fill: 'transparent', class: 'lb-pareto-hit'
                }, group);
                const title = svgNode('title', {}, hit);
                title.textContent = `${point.row.model} — ${point.value.toFixed(1)}% at ${point.time.minutes.toFixed(1)} min`;
                const show = ev => showParetoTip(plot, point.row, point.time, ev);
                hit.addEventListener('mouseenter', show);
                hit.addEventListener('mousemove', show);
                hit.addEventListener('mouseleave', () => hideLeaderboardTip(plot));
            });
        }
        if (animate && !reduced && plot.classList.contains('is-visible')) {
            plot.classList.add('is-reset');
            plot.classList.remove('is-visible');
            void plot.offsetWidth;
            plot.classList.remove('is-reset');
            requestAnimationFrame(() => plot.classList.add('is-visible'));
        }
    }

    redraw(false);
}

function initLeaderboardChart() {
    const charts = [...document.querySelectorAll('.lb-score-chart')];
    if (!charts.length) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || !('IntersectionObserver' in window)) {
        charts.forEach(chart => chart.classList.add('is-visible'));
        return;
    }
    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            const chart = entry.target;
            if (entry.isIntersecting) {
                chart.classList.remove('is-reset');
                requestAnimationFrame(() => chart.classList.add('is-visible'));
            } else {
                chart.classList.add('is-reset');
                chart.classList.remove('is-visible');
                void chart.offsetWidth;
                chart.classList.remove('is-reset');
            }
        });
    }, { threshold: 0.2, rootMargin: '0px 0px -8% 0px' });
    charts.forEach(chart => observer.observe(chart));
}

function initLeaderboard() {
    renderLeaderboardChart();
    renderLeaderboardParetoChart();
    initLeaderboardChart();
}

function initScrollMotion() {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    document.documentElement.classList.add('motion-ready');
    const sections = document.querySelectorAll('body > section:not(.hero), body > footer');
    sections.forEach(section => section.classList.add('scroll-reveal'));
    const revealAll = () => sections.forEach(section => section.classList.add('is-visible'));
    requestAnimationFrame(() => {
        sections.forEach(section => {
            const rect = section.getBoundingClientRect();
            if (rect.top < window.innerHeight * 1.15 && rect.bottom > 0) section.classList.add('is-visible');
        });
    });
    if (!('IntersectionObserver' in window)) return revealAll();
    const observer = new IntersectionObserver(entries => {
        entries.forEach(entry => {
            if (!entry.isIntersecting) return;
            entry.target.classList.add('is-visible');
            observer.unobserve(entry.target);
        });
    }, { threshold: 0.08, rootMargin: '0px 0px -8% 0px' });
    sections.forEach(section => observer.observe(section));
    window.setTimeout(revealAll, 1200);
}

document.addEventListener('DOMContentLoaded', () => {
    renderCategoryStrip();
    renderInstitutionStrip();
    renderTaskCatalog();
    renderLeaderboard();
    initLeaderboard();
    initScrollMotion();
});
