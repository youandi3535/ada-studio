// 1단계 세부 단계 화면 — 혼자 도는 서버(step_diagnosis.html)와 앱(app.py)이 함께 쓴다.
//   DiagnosisScreen.open(그릴 자리, {send, mark, may, covered})
//     send, mark: 사람의 행동과 단계의 확인을 보내는 함수
//     may: 지금 답을 고칠 수 있는지
//     covered: 다른 팝업에 글을 적는 중인지(그동안 최종 확인 팝업을 띄우지 않는다)
//   DiagnosisScreen.show(화면 값) : 서버의 build_screen_view 가 만든 값을 그린다
// 숫자와 글은 모두 서버가 만든 것이다. 여기서는 그리고, 사람의 행동을 {do: …} 로 보내기만 한다.
const DiagnosisScreen = (function () {
  let root = null, send = null, mark = null, may = () => true, covered = () => false;
  const $ = i => root && root.querySelector('#s1-' + i),
    esc = s => String(s ?? '').replace(
      /[&<>"']/g,
      m => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[m]),
    ),
    formatNumber = x => Number(x).toLocaleString('ko-KR');
  const LAB = {ok: '확인됨', guess: '추정', open: '애매함', unseen: '확인 못 함', made: '지음', warn: '주의'},
    CLS = {ok: 'ok', guess: 'gu', open: 'am', unseen: 'un', made: 'mk', warn: 'warn'};
  const PAGE = 6;
  let fixing = null, S = null, sel = null, draft = {}, marks = {}, key = '', page = 0, sending = false,
    seen = '', checked = '', busyFrom = 0, doing = '';

  const curIndex = () => {
    const i = S.steps.findIndex(s => s.status !== 'done');
    return i < 0 ? S.steps.length - 1 : i;
  };
  // 확인을 기다리는 동안에는 마지막으로 끝난 단계를 본다
  const findShownIndex = () => sel !== null ? sel : curIndex() - (S.review.waiting ? 1 : 0);
  const countWaited = () => S.busy ? Math.round((Date.now() - busyFrom) / 1000) + '초 지남' : '';

  function keyOf(n) {
    return (n.asks || []).map(a => a.id + a.mark + JSON.stringify(a.earlier || 0)).join('|') + '@'
      + (n.asks && n.asks.length ? n.steps.findIndex(s => s.status !== 'done') : '');
  }
  function showView(n) {
    if (n === S) {  // 값은 그대로여도, 가리던 팝업이 닫혔으면 최종 확인이 뜬다
      FinalCheck.draw(S, findShownIndex());
      return;
    }
    S = n;
    if (!S.steps.length) return;
    const say = S.busy ? S.busy.say : '';
    if (say !== doing) {
      doing = say;
      busyFrom = Date.now() - (S.busy ? S.busy.sec * 1000 : 0);
    }
    const k = keyOf(S);
    // 앞 단계를 보며 확인하는 중이면 그대로 둔다(띠에 '질문에 답하기'가 뜬다).
    // 질문이 잠깐 사라졌다 그대로 돌아오면 고르던 답을 지우지 않는다
    if (k !== key && S.asks.length) {
      const was = draft;
      key = k;
      draft = {};
      page = 0;
      sending = false;
      S.asks.forEach(a => {
        const d = was[a.id];
        if (a.earlier) draft[a.id] = restoreAnswer(a);
        else if (d && (d.how === 'text' || marks[a.id] === a.mark)) draft[a.id] = d;
      });
      marks = Object.fromEntries(S.asks.map(a => [a.id, a.mark]));
    }
    const sig = JSON.stringify([
      S.round, S.version, S.steps.map(s => s.status), say, S.stopped, S.notice, S.may_go_without, S.finished,
      sel, k, may(),
    ]);
    const review = JSON.stringify(S.review);
    if (sig !== seen) {
      seen = sig;
      sending = false;
      drawScreen();
    } else if (review !== checked) drawChecks();
    checked = review;
  }
  function drawChecks() {
    $('rail').innerHTML = buildRail();
    FinalCheck.draw(S, findShownIndex());
  }

  // ── 답 ──────────────────────────────────────────────────────
  // 앞서 한 답을 지금 질문의 모양으로 채운다
  function restoreAnswer(a) {
    const e = a.earlier, ok = new Set(a.options.map(o => String(o.value)));
    if (e.how === 'yes' && a.suggest === null && a.kind !== 'codes') return undefined;
    if (e.how === 'yes' && JSON.stringify(e.value) !== JSON.stringify(a.suggest)) {
      return Array.isArray(e.value) || ok.has(String(e.value))
        ? {how: 'no', value: e.value}
        : {how: 'text', text: String(e.value || '')};
    }
    if (a.kind === 'multi' && Array.isArray(e.value) && !e.value.every(v => ok.has(String(v)))) return undefined;
    if (a.kind === 'codes') {
      return {how: e.how === 'unknown' ? 'unknown' : 'text', value: {...a.fill, ...(e.value || {})}};
    }
    return {how: e.how, value: e.value, text: e.text || (a.kind === 'meaning' ? e.value || '' : '')};
  }
  const joinLabels = (a, v) => (Array.isArray(v) ? v : [v])
    .map(x => (a.options.find(o => String(o.value) === String(x)) || {label: x}).label).join(', ');
  // 보낼 수 있게 다 적었는지
  function isAnswered(a) {
    const d = draft[a.id];
    if (!d || !d.how) return false;
    if (d.how === 'yes' || d.how === 'unknown') return true;
    if (a.kind === 'codes') {
      return /^(meanings|short_names):/.test(a.id) || Object.values(d.value || {}).some(v => (v || '').trim());
    }
    if (a.kind === 'meaning') return d.how === 'no' || !!(d.text || '').trim();
    if (a.kind === 'topic') return d.how === 'text' ? !!(d.text || '').trim() : !!d.value;
    if (d.how === 'text') return !!(d.text || '').trim();
    return Array.isArray(d.value) ? d.value.length > 0 : d.value !== undefined && d.value !== null && d.value !== '';
  }

  // ── 왼쪽 단계 목록과 표 ─────────────────────────────────────
  function buildRail() {
    const T = {done: '끝', now: '보는 중', ask: '답을 기다림', stop: '멈춤', todo: '차례 전'},
      C = {done: 'done', now: 'now', ask: 'now ask', stop: 'now ask', todo: ''};
    return S.steps.map((s, i) => `<li><button class="${C[s.status]} ${
      i === findShownIndex() ? 'sel' : ''}" data-i="${i}" ${
      s.status === 'todo' ? 'disabled' : ''} ${i === curIndex() ? 'aria-current="step"' : ''}><span class="n">${
      s.status === 'done' ? '✓' : i + 1}</span><span>${esc(s.name)}${
      FinalCheck.label(S, s.id)
        || `<small>${s.status === 'done' && s.answers.length ? '끝 · 답 적용됨' : T[s.status]}</small>`
    }</span></button></li>`).join('');
  }
  function buildTables(s, fold) {
    return (s.tables || []).filter(T => !!T.fold === fold).map(T => {
      const t = `<div class="prof">${fold ? '' : `<h3>${esc(T.title)}</h3>`}<table><thead><tr>${
        T.head.map(x => `<th>${esc(x)}</th>`).join('')}</tr></thead><tbody>${
        T.rows.map(r => `<tr>${r.map(x => `<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table>${
        T.foot ? `<p class="src">${esc(T.foot)}</p>` : ''}</div>`;
      return fold
        ? `<details data-d="${esc(T.title)}" ${open.has(T.title) ? 'open' : ''}><summary>표로 보기: ${
          esc(T.title)}</summary>${t}</details>`
        : t;
    }).join('');
  }

  // ── 그림 ────────────────────────────────────────────────────
  const open = new Set(),
    formatShare = (n, t) => {
      const p = t ? n / t * 100 : 0;
      return p === 0 ? '0%' : p < 0.1 ? '0.1% 미만' : p > 99.9 && p < 100 ? '99.9% 이상'
        : (p < 10 ? p.toFixed(1) : Math.round(p)) + '%';
    },
    buildTip = t => `data-tip="${esc(t)}"`;
  const buildLegend = k => `<div class="leg">${
    k.map(x => `<span class="t-${x.tone}"><i></i>${esc(x.name)}</span>`).join('')}</div>`;
  const buildChips = (a, t) => `<div class="tl">${
    a.slice(0, 24).map(x => `<span class="t-${t}" ${buildTip(x)}>${esc(x)}</span>`).join('')}${
    a.length > 24 ? `<span class="t-off" ${buildTip(a.slice(24).join(', '))}>외 ${a.length - 24}개</span>` : ''}${
    a.length ? '' : '<span class="t-off">없음</span>'}</div>`;
  const DRAW = {
    gate: c => {
      const later = c.rows.some(r => r.ok === false) ? '보지 않음' : '아직';
      return `<div class="gate">${c.rows.map(r => {
        const k = r.ok === null ? 'todo' : r.ok ? 'yes' : 'no';
        return `<div class="g ${k}"><i>${k === 'yes' ? '✓' : k === 'no' ? '✕' : ''}</i><b>${
          esc(r.name)}</b><span class="track" ${r.share === null ? 'style="visibility:hidden"' : ''}><i style="width:${
          Math.min(100, Math.max(1, (r.share || 0) * 100))}%"></i></span><span>${esc(r.value || '-')}</span><small>${
          esc(r.limit)}</small><em>${k === 'yes' ? '통과' : k === 'no' ? '불가' : later}</em></div>`;
      }).join('')}</div>`;
    },
    meters: c => c.rows.map(r => `<div class="row" ${
      buildTip(`${r.name} ${formatNumber(r.n)} / 최대 ${formatNumber(r.max)}`)}><span>${r.name} ${
      formatNumber(r.n)}</span><span class="tr"><span class="track"><i class="t-a" style="width:${
      r.n / r.max * 100}%"></i></span><em>${formatShare(r.n, r.max)}</em></span></div>`).join('')
      + '<p class="src">막대가 다 차면 받을 수 있는 최대 크기입니다.</p>',
    tiles: c => c.groups.map(g => `<div class="grp"><span>${esc(g.name)}<b>${g.items.length}개</b></span>${
      buildChips(g.items, g.tone)}</div>`).join(''),
    split: c => {
      const t = c.parts.reduce((a, p) => a + p.n, 0);
      return `<div class="seg">${c.parts.map(p => `<i class="t-${p.tone}" style="flex:${p.n}" ${
        buildTip(`${p.name} ${formatNumber(p.n)}${c.unit} (${formatShare(p.n, t)})`)}></i>`).join('')
      }</div><div class="nums">${
        c.parts.map(p => `<span class="t-${p.tone}"><b>${formatNumber(p.n)}${esc(c.unit)}</b><i class="sw"></i>${
          esc(p.name)} ${
          formatShare(p.n, t)}</span>`).join('')}</div>`;
    },
    bars: c => {
      const m = Math.max(...c.rows.map(r => r.n), 1), t = c.whole || c.rows.reduce((a, r) => a + r.n, 0);
      return c.rows.map(r => `<div class="row" ${
        buildTip(`${r.name} ${formatNumber(r.n)}${c.unit} (${formatShare(r.n, t)})`)}><span>${
        esc(r.name)}</span><span class="tr t-${r.tone}"><i style="width:${r.n / m * 62}%"></i><em>${formatNumber(r.n)}${
        c.unit === '줄' ? ` · ${formatShare(r.n, t)}` : c.unit}</em></span></div>`).join('')
        + (c.note ? `<p class="src">${esc(c.note)}</p>` : '');
    },
    stacks: c => {
      const used = c.keys.map((k, i) => c.rows.some(r => r.v[i]));
      return buildLegend(c.keys.filter((k, i) => used[i])) + c.rows.map(r => {
        const t = r.v.reduce((a, b) => a + b, 0),
          say = c.keys.map((k, i) => r.v[i] ? `${k.name} ${formatNumber(r.v[i])}${c.unit}` : '')
            .filter(Boolean).join(', ');
        const off = c.keys.findIndex(k => k.tone === 'off'), n = off < 0 ? t : t - r.v[off];
        return `<div class="row" ${buildTip(`${r.name}: ${say || 0}`)}><span>${
          esc(r.name)}</span><span class="tr"><span class="stack track st">${
          r.v.map((v, i) => v ? `<i class="t-${c.keys[i].tone}" style="width:${v / c.full * 100}%"></i>` : '').join('')
        }</span><em>${formatNumber(n)}${
          c.unit === '줄' ? ` · ${formatShare(n, off < 0 ? c.full : t)}` : c.unit}</em></span></div>`;
      }).join('');
    },
    pairs: c => buildLegend(c.keys) + c.rows.map(r => {
      const m = Math.max(...r.v, 1), x = r.v[1] ? r.v[0] / r.v[1] : 0;
      return `<div class="row"><span ${buildTip(r.name)}>${
        esc(r.name)}</span><span style="display:flex;align-items:center;gap:12px"><span style="flex:1;min-width:0">${
        r.v.map((v, i) => `<span class="tr t-${c.keys[i].tone}" ${
          buildTip(`${c.keys[i].name} ${formatNumber(v)}줄`)}><i style="width:${
          v / m * 74}%;height:9px;margin:1px 0"></i><em style="font-size:11.5px;line-height:1.1">${
          formatNumber(v)}</em></span>`).join('')}</span><b style="width:64px;text-align:right">${
        x ? (x < 10 ? x.toFixed(1) : formatNumber(Math.round(x))) + '배' : ''}</b></span></div>`;
    }).join('') + '<p class="src">막대는 열마다 따로 견준 길이입니다. 배수가 클수록 한 값에 몰려 있습니다.</p>',
    map: c => {
      const w = c.columns.length, h = c.cells.length;
      return `<svg class="map" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="${
        esc(c.title)}">${c.cells.map((r, y) => r.map((v, x) => `<rect x="${x + .03}" y="${
        y}" width=".94" height="1.02" fill="var(--b)" fill-opacity="${v}" ${
        buildTip(`${c.columns[x]}, 약 ${formatNumber(Math.round(y * c.rows / h) + 1)}번째 줄부터: ${
          Math.round(v * 100)}% 비어 있음`)
      }/>`).join('')).join('')}</svg>${
        w <= 10 ? `<div class="mapn">${c.columns.map(x => `<span ${buildTip(x)}>${esc(x)}</span>`).join('')}</div>` : ''
      }<p class="src">진할수록 그 자리의 줄이 많이 비어 있습니다.</p>`;
    },
    cards: c => {
      const fix = c.fix && S.steps[findShownIndex()].status !== 'ask', k = 'c:' + c.title, all = open.has(k),
        part = all ? c.cards : c.cards.slice(0, 12);
      return (c.about !== undefined
        ? `<div class="sayfix"><span>무슨 자료: <b>${esc(c.about)}</b></span>${
          fix ? buildFixer('', c.about) : ''}</div>`
        : '') + `<div class="cards">${part.map(x => buildColumnCard(x, fix)).join('')}</div>${
        c.cards.length > 12
          ? `<button class="btn" style="margin-top:10px" data-more="${esc(k)}">${
            all ? '접기' : `나머지 ${c.cards.length - 12}개도 보기`}</button>`
          : ''}`;
    },
    learn: c => {
      const drawRows = (n, f) => `<svg viewBox="0 0 120 58" aria-hidden="true">${
        [0, 20, 40].map(y => Array.from({length: n}, (_, x) => `<rect x="${(120 - n * 30) / 2 + x * 30}" y="${
          y}" width="27" height="15" rx="3" fill="${f}"/>`).join('')).join('')}</svg>`;
      return `<div class="learn"><div>${
        drawRows(3, 'var(--a)')}<b>이 표의 열들</b>적힌 값 그대로 씁니다</div><span>맞히기 →</span><div>${
        drawRows(1, 'var(--b)')}<b>맞힐 결과</b>이 표에 적힌 결과</div></div>`;
    },
    files: c => {
      const drawBox = (x, y, w, ht, f, d) => `<rect x="${x}" y="${y}" width="${w}" height="${ht}" rx="4" fill="${f}"${
          d ? ' stroke="var(--b)" stroke-width="2" stroke-dasharray="4 3"' : ''}/>`,
        A = 'var(--a)', O = 'var(--b)', G = '#c3cfdf';
      const P = {
        stack: drawBox(20, 2, 60, 24, A) + drawBox(20, 30, 60, 24, O),
        join: drawBox(10, 10, 38, 36, A) + drawBox(51, 10, 38, 36, O),
        link: drawBox(4, 10, 32, 36, A)
          + `<path d="M38 28H62" stroke="var(--b)" stroke-width="3" stroke-dasharray="5 4"/>`
          + drawBox(64, 10, 32, 36, O),
        skip: drawBox(4, 10, 32, 36, A) + drawBox(64, 10, 32, 36, G),
        ask: drawBox(4, 10, 32, 36, A)
          + `<text x="50" y="35" text-anchor="middle" font-size="20" font-weight="700" fill="var(--b)">?</text>`
          + drawBox(64, 10, 32, 36, O),
      };
      const L = {
        stack: '아래로 이어 붙임', join: '옆으로 합침', link: '합치지 않고 연결만', skip: '쓰지 않음', ask: '정하는 중',
      };
      return `<p class="src">파랑: ${esc(c.base)} (${formatNumber(c.rows)}줄)</p>` + c.items.map(o =>
        `<div style="display:flex;gap:16px;align-items:center;padding:9px 0;border-top:1px solid #e5ecf5">`
        + `<svg viewBox="0 0 100 56" width="100" height="56" aria-hidden="true">${
          P[o.how] || P.ask}</svg><div style="min-width:0"><b>${esc(o.name)}</b> ${
          formatNumber(o.rows)}줄<br>${L[o.how] || L.ask}${
          o.text ? ` · ${esc(o.text)}` : ''}${
          o.match != null
            ? `<div class="tr t-a" style="margin-top:4px"><i style="width:${o.match * 55}%"></i><em>짝이 맞는 줄 ${
              Math.round(o.match * 100)}%</em></div>`
            : ''}</div></div>`).join('');
    },
    record: c => {
      const [used] = c.labels || ['쓰는 열'], [, left] = c.labels || ['', '빼는 열'];
      return `<div class="sides"><div><b>${esc(used)} ${c.known.length}개</b>${
        buildChips(c.known, 'a')}</div><div class="hol"><b>${esc(left)} ${c.later.length}개</b>${
        buildChips(c.later, 'off')}<b style="margin:12px 0 7px">맞힐 값</b>${
        buildChips([c.target + ' = ?'], 'b')}</div></div>`;
    },
    shapes: c => {
      const drawGrid = f => {
          let o = '';
          for (let y = 0; y < 4; y++) {
            for (let x = 0; x < 5; x++) {
              o += `<rect x="${x * 24 + 1}" y="${y * 16 + 1}" width="22" height="14" rx="2" fill="${f(x, y)}"/>`;
            }
          }
          return `<svg viewBox="0 0 120 66" aria-hidden="true">${o}</svg>`;
        },
        g = 'var(--off)', a = 'var(--a)';
      const grouped = `<svg viewBox="0 0 120 66" aria-hidden="true">${
        [0, 1, 2].map(i => `<rect x="${4 + i * 13}" y="8" width="10" height="${50}" rx="2" fill="${g}"/>`).join('')
      }<path d="M50 33h18m-6-6 6 6-6 6" stroke="#8ea3bd" stroke-width="3" fill="none"/>`
        + `<rect x="78" y="8" width="36" height="50" rx="4" fill="${a}"/>`
        + `<text x="96" y="40" text-anchor="middle" fill="#fff" font-size="20" font-weight="700">Σ</text></svg>`;
      const fixed = `<svg viewBox="0 0 120 66" aria-hidden="true">`
        + `<rect x="26" y="4" width="68" height="58" rx="4" fill="${g}"/>${
          [0, 1, 2].map(i => `<rect x="34" y="${13 + i * 16}" width="26" height="8" rx="2" fill="#8ea3bd"/>`
            + `<rect x="66" y="${13 + i * 16}" width="20" height="8" rx="2" fill="${a}"/>`).join('')}</svg>`;
      return `<div class="shp">${[
        ['record', '하나씩 적은 기록', drawGrid((x, y) => y === 0 ? '#8ea3bd' : y === 2 ? a : g)],
        ['flipped', '행과 열이 뒤바뀜', drawGrid((x, y) => x === 0 ? '#8ea3bd' : x === 2 ? a : g)],
        ['grouped', '여러 건을 묶어 센 표', grouped],
        ['fixed', '정해 둔 값·빈 양식', fixed],
      ].map(([v, l, p]) => `<div class="${c.picked === v ? 'on' : ''}">${p}<br>${l}${
        c.picked === v ? ' ✓' : ''}</div>`).join('')}</div>`;
    },
  };
  // 뜻을 고쳐 적는 칸, 또는 그 칸을 여는 단추
  function buildFixer(n, was) {
    if (fixing && fixing.n === n) {
      return `<span class="fx"><input class="free" id="s1-fixtext" aria-label="맞는 뜻" maxlength="300"`
        + ` placeholder="맞는 뜻을 적어 주세요" value="${esc(fixing.text)}">`
        + `<button class="btn" id="s1-fixgo">이 뜻으로 다시 진단</button>`
        + `<button class="btn" id="s1-fixno">그만두기</button></span>`;
    }
    if (!may()) return '';
    return `<button class="lnk" data-fix="${esc(n)}" data-was="${esc(was || '')}">뜻이 틀렸나요?</button>`;
  }
  const CARD_STATE = {
    named: 'AI 가 읽음', counted: '번호로만 앎', together: '한 번에 확인', written: '설명표에 적힘', guess: '추정',
    unseen: '모름',
  };
  const buildCardState = c => `<span class="pill t-${
    ['named', 'together', 'counted'].includes(c.state) ? 'a' : c.state === 'written' ? 'ok' : c.state}">${
    ({ok: c.codes === undefined ? '확인됨' : '사람이 확인', ...CARD_STATE})[c.state]}</span>`;
  // 숫자·날짜 열의 분포
  function buildHistogram(c) {
    const m = Math.max(...c.n), w = 100 / c.n.length;
    const bars = c.n.map((n, i) => {
      const h = n ? Math.max(1.6, n / m * 38) : 0;
      return `<rect x="${i * w + .25}" y="${40 - h}" width="${w - .5}" height="${h}" fill="var(--${
        c.at === i || c.far[i] ? 'b' : 'a'})"/><rect x="${i * w}" y="0" width="${w}" height="40" fill="transparent" ${
        buildTip(`${c.edges[i]} ~ ${c.edges[i + 1]}: ${formatNumber(n)}줄`)}/>`;
    }).join('');
    const b = `<svg viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="${esc(c.name)} 분포">${
      bars}</svg><div class="ax"><span>${esc(c.low)}</span>${
      c.dates ? '' : `<span>가운데 ${esc(c.mid)}</span>`}<span>${esc(c.high)}</span></div>`;
    if (c.mark !== null) return b + `<div class="hole">주황 막대에 ${esc(c.mark)} 이(가) 있습니다</div>`;
    return c.far_rows ? b + `<div class="hole">유난히 먼 값 ${formatNumber(c.far_rows)}줄</div>` : b;
  }
  // 값이 몇 가지뿐인 열에서 많이 나온 값
  function buildTopValues(c) {
    const m = Math.max(...c.top.map(t => t.n), c.rest || 0);
    return c.top.map(t => `<div class="row" ${
      buildTip(`${t.name} ${formatNumber(t.n)}줄 (${formatShare(t.n, c.rows)})`)}><span>${
      esc(t.name)}</span><span class="tr t-${t.mark ? 'b' : 'a'}"><i style="width:${t.n / m * 55}%"></i><em>${
      formatShare(t.n, c.rows)}</em></span></div>`).join('') + (c.more
      ? `<div class="row" ${buildTip(`나머지 ${c.more}가지 ${formatNumber(c.rest)}줄`)}><span>그 밖 ${
        formatNumber(c.more)}가지</span><span class="tr t-off"><i style="width:${c.rest / m * 55}%"></i><em>${
        formatShare(c.rest, c.rows)}</em></span></div>`
      : '');
  }
  // 열 하나의 카드
  function buildColumnCard(c, fix) {
    let b = c.kind === 'hist' ? buildHistogram(c)
      : c.kind === 'top' ? buildTopValues(c)
      : `<p>${esc(c.text || '')}</p>`;
    if (c.blank) b += `<div class="hole">빈칸 ${formatNumber(c.blank)}줄 (${formatShare(c.blank, c.rows)})</div>`;
    return `<div class="cd">${c.state ? buildCardState(c) : ''}<b ${buildTip(c.name)}>${esc(c.name)}</b>${
      c.say ? `<p>${esc(c.say)}</p>` : ''}${c.codes ? `<p class="src">${esc(c.codes)}</p>` : ''}${b}${
      fix ? buildFixer(c.name, c.say === '모름' ? '' : c.say) : ''}</div>`;
  }
  const WIDE = new Set(['cards', 'learn', 'record', 'tiles', 'shapes']);
  const buildChart = (c, wide) => `<div class="ch ${wide || WIDE.has(c.type) ? 'wide' : ''}">${
    c.title ? `<h3>${esc(c.title)}</h3>` : ''}${DRAW[c.type](c)}</div>`;
  // 좁은 그림이 홀수 개면 마지막 것을 넓게 그려 빈자리를 없앤다
  const buildCharts = a => {
    if (!a || !a.length) return '';
    const narrow = a.filter(x => !WIDE.has(x.type)), last = narrow.length % 2 === 1 ? narrow.pop() : null;
    return `<div class="charts">${a.map(c => buildChart(c, c === last)).join('')}</div>`;
  };

  // ── 가운데: 보고 있는 단계 ──────────────────────────────────
  function buildCheckNotes(s) {
    const a = s.checks || [], odd = a.filter(c => ['guess', 'unseen', 'warn', 'open'].includes(c.state));
    if (!a.length) return '';
    const T = `<table><thead><tr><th style="width:27%">확인한 것</th><th>본 내용</th><th>판단</th>`
      + `<th>누가</th></tr></thead>`
      + `<tbody>${a.map(c => `<tr><td>${esc(c.name)}</td><td>${esc(c.text)}</td><td class="st ${CLS[c.state]}">${
        LAB[c.state]}</td><td class="who">${esc(c.who)}</td></tr>`).join('')}</tbody></table>`;
    return (odd.length
      ? `<ul class="notes">${odd.slice(0, 5).map(c => `<li><span class="st ${CLS[c.state]}">${
        LAB[c.state]}</span><span><b>${esc(c.name)}</b> ${esc(c.text)}</span></li>`).join('')}</ul>`
      : '') + `<details data-d="checks" ${open.has('checks') ? 'open' : ''}><summary>확인한 것 ${a.length}개 모두 보기${
      odd.length > 5 ? ` (확인됨이 아닌 것 ${odd.length}개)` : ''}</summary>${T}</details>`;
  }
  const buildStopBox = () => `<div class="stopbox" style="margin:0 0 16px"><b>여기서 멈췄습니다</b><p>${
    esc(S.stopped)}</p>${
    S.no_answer
      ? `<p style="margin-top:10px"><button class="btn" id="s1-again">다시 시도</button>${
        S.may_go_without
          ? ` <button class="btn" id="s1-without">이 확인 없이 계속</button></p>`
            + `<p>이 확인 없이 계속하면 '확인 못 함'으로 적고, 판정은 '주의'가 됩니다.`
          : ''}</p>`
      : ''}</div>`;
  // 이 단계에서 사람이 한 답. 많으면 접어 둔다
  function buildAnswers(s) {
    const A = s.answers.map(a => `<p class="ans" style="margin:3px 0">${esc(a.title)} → ${esc(a.answer)}</p>`).join('');
    return s.answers.length > 4
      ? `<details class="ans2" data-d="ans" ${open.has('ans') ? 'open' : ''}><summary>하신 답 ${
        s.answers.length}개</summary>${A}</details>`
      : `<div class="res" style="margin:0 0 14px"><b>하신 답</b>${A}</div>`;
  }
  function buildFoot(s, i, live) {
    const saved = s.status === 'done'
      ? `<span>${new Date(s.at).toLocaleTimeString('ko-KR')} 저장함</span>${
        s.sec ? `<span>AI가 걸린 시간 ${s.sec}초</span>` : ''}`
      : '';
    const redo = s.status === 'done' || (s.status === 'stop' && (i || s.fixable !== false))
      ? `<button class="btn" id="s1-redo" data-step="${s.id}" ${
        may() ? '' : 'disabled title="지금 보는 것이 끝나면 고칠 수 있습니다"'}>이 답 고치기</button>`
      : '';
    const back = !live && !S.finished && !S.review.waiting
      ? `<button class="btn" id="s1-back">진행 중인 단계로</button>`
      : '';
    return `<div class="foot">${saved}${redo}${back}</div>`;
  }
  function buildWork() {
    const i = findShownIndex(), s = S.steps[i], live = i === curIndex() && s.status !== 'done';
    let h = S.notice ? `<p class="tell" role="alert">${esc(S.notice)}</p>` : '';
    h += `<h2>${i + 1}. ${esc(s.name)}</h2><p class="goal">${esc(s.goal)}${
      i ? ` · 앞의 ${i}개 단계 기록을 모두 받았습니다` : ''}</p>`;
    if (s.status === 'stop') h += buildStopBox();
    if (s.status === 'done') h += `<p class="head">${esc(s.result)}</p>`;
    if (live && s.status === 'now') {
      h += `<div class="think" role="status" style="margin:0 0 16px"><b class="dots">${
        esc(S.busy ? S.busy.say : '계산하고 있어요.')}</b><small id="s1-sec">${countWaited()}</small></div>`;
    }
    if (live && s.status === 'ask') h += buildQuestions(s);
    h += buildCharts(s.charts) + buildTables(s, false);
    if (s.status === 'done' && s.answers.length) h += buildAnswers(s);
    h += buildCheckNotes(s) + buildTables(s, true);
    return live && s.status === 'ask' ? h : h + buildFoot(s, i, live);  // 답하는 중에는 질문 창의 단추만 둔다
  }

  // ── 질문 ────────────────────────────────────────────────────
  function buildQuestions(s) {
    const all = S.asks, pages = Math.ceil(all.length / PAGE), part = all.slice(page * PAGE, page * PAGE + PAGE),
      left = all.filter(a => !isAnswered(a)).length;
    const turn = pages > 1
      ? `<div class="pg"><button class="btn" data-pg="-1" ${page ? '' : 'disabled'}>이전</button>${
        page + 1} / ${pages}쪽<button class="btn" data-pg="1" ${page < pages - 1 ? '' : 'disabled'}>다음</button>`
        + `<button class="btn" id="s1-yesall">한 장씩 볼 것만 빼고 이 쪽은 모두 네</button></div>`
      : '';
    return `<div class="win in" role="dialog" aria-label="확인 질문"><h3>${
      all.length === 1 ? '확인해 주세요' : `${all.length}가지를 확인해 주세요`
    }</h3><p>답을 적용한 뒤 다음으로 갑니다.</p>` + part.map(buildQuestion).join('') + turn
      + `<button class="go" id="s1-go" ${left || sending ? 'disabled' : ''}>${
        left ? `아직 ${left}개 남았습니다` : '답 적용하고 다음으로'}</button></div>`;
  }
  const buildHowButton = (a, how, text) => {
    const on = (draft[a.id] || {}).how === how;
    return `<button class="btn ${on ? 'on' : ''}" aria-pressed="${on}" data-a="${
      esc(a.id)}" data-how="${how}">${text}</button>`;
  };
  const buildPickButton = (a, o, on) =>
    `<button class="btn ${on ? 'on' : ''}" data-a="${esc(a.id)}" data-pick="${esc(o.value)}">${esc(o.label)}</button>`;
  const UNKNOWN = '모름 (AI 판단으로 진행)';
  // 보기 가운데 하나를 바로 고르는 질문(주제, 짐작이 없는 뜻)
  function buildPickQuestion(a, d) {
    return `<div class="picks">${
      a.options.map(o => buildPickButton(a, o, d.how === 'no' && d.value === o.value)).join('')
    }</div><div class="choices" style="margin-top:9px">${buildHowButton(a, 'unknown', UNKNOWN)}${
      buildHowButton(a, 'text', '직접 입력')}</div>${d.how === 'text' ? buildTextInput(a, d) : ''}`;
  }
  // 값마다 뜻을 적는 질문
  function buildCodesQuestion(a, d) {
    const has = a.suggest !== null, id = esc(a.id);
    let h = `<div class="choices">${has ? buildHowButton(a, 'yes', '네') : ''}${buildHowButton(a, 'unknown', UNKNOWN)}${
      buildHowButton(a, 'text', has ? '아니요, 직접 고치기' : '직접 입력')}</div>`;
    if (d.how === 'text') {
      h += `<div class="codes">${a.codes.map((v, i) => `<label><b>${
        esc(v)}</b><input class="free" data-free="${id}#${i}" data-code="${esc(v)}" data-q="${
        id}" placeholder="뜻" value="${esc((d.value || {})[v] || '')}"></label>`).join('')}</div>`;
    }
    const t = d.how === 'yes' ? a.effects.yes : d.how === 'unknown' ? a.effects.unknown : '';
    return h + (t ? `<p class="ap"><b>이렇게 적용합니다:</b> ${esc(t)}</p>` : '');
  }
  // 고른 답이 무엇을 바꾸는지
  function describeEffect(a, d) {
    const e = a.effects || {};
    if (d.how === 'yes') return e.yes;
    if (d.how === 'unknown') return e.unknown;
    if (d.how === 'no' && a.kind === 'meaning') return (d.text || '').trim() ? '적어 주신 내용으로 넘깁니다.' : e.no;
    return d.value !== undefined && d.value !== null ? joinLabels(a, d.value) : '';
  }
  // 짐작이 맞는지 묻는 질문
  function buildYesNoQuestion(a, d) {
    const id = esc(a.id), has = a.suggest !== null, chosen = (d.value || []);
    let h = `<div class="choices">${
      has ? buildHowButton(a, 'yes', '네') + buildHowButton(a, 'no', '아니요')
        : a.options.length ? buildHowButton(a, 'no', '보기에서 고르기') : ''
    }${buildHowButton(a, 'unknown', UNKNOWN)}${buildHowButton(a, 'text', '직접 입력')}</div>`;
    if (d.how === 'no' && a.kind === 'meaning') {
      h += `<input class="free" data-free="${id}" aria-label="맞는 내용"`
        + ` placeholder="맞는 내용을 아시면 적어 주세요 (비워 두어도 됩니다)" value="${esc(d.text || '')}">`;
    }
    if (d.how === 'no' && a.kind === 'multi') {
      h += `<div class="picks">${a.options.map(o => `<label><input type="checkbox" data-a="${id}" data-chk="${
        esc(o.value)}" ${chosen.map(String).includes(String(o.value)) ? 'checked' : ''}>${
        esc(o.label)}</label>`).join('')}</div>`;
    }
    if (d.how === 'no' && a.kind === 'single') {
      const others = a.options.filter(o => String(o.value) !== 'unknown' && (!has || o.value !== a.suggest));
      h += `<div class="picks">${others.map(o => buildPickButton(a, o, d.value === o.value)).join('')}</div>`;
    }
    if (d.how === 'text') h += buildTextInput(a, d);
    const t = describeEffect(a, d);
    return h + (t ? `<p class="ap" ><b>이렇게 적용합니다:</b> ${esc(t)}</p>` : '');
  }
  // 질문 하나
  function buildQuestion(a) {
    const d = draft[a.id] || {}, has = a.suggest !== null;
    const solo = a.chart && a.chart.type === 'cards' && a.chart.cards.length === 1;
    let h = `<div class="q ${solo ? 'two' : ''}"><div>${
      a.from ? `<p class="frm">${esc(a.from)}</p>` : ''}<p class="t">${esc(a.title)}</p>`;
    if (a.earlier) h += `<p class="was">앞서 하신 답을 채워 두었습니다. 그대로 맞는지 봐 주세요.</p>`;
    if (a.guess) {
      h += `<p class="g"><small>AI 짐작</small> <b>${esc(a.guess)}</b><br>${
        has ? '맞습니까?' : '모르는 값이 있습니다. 직접 입력에서 채워 주세요.'}</p>`;
    }
    h += `<p class="e">${esc(a.why)}${a.ai_why ? ` AI가 본 까닭: ${esc(a.ai_why)}` : ''}</p>`;
    if (a.chart && !solo) h += `<div class="charts">${buildChart(a.chart, true)}</div>`;
    if (a.kind === 'topic' || a.kind === 'meaning' && a.options.length && !has) h += buildPickQuestion(a, d);
    else h += a.kind === 'codes' ? buildCodesQuestion(a, d) : buildYesNoQuestion(a, d);
    return h + '</div>' + (solo ? buildColumnCard(a.chart.cards[0]) : '') + '</div>';
  }
  // 직접 적는 칸
  function buildTextInput(a, d) {
    const need = a.options.length && !['meaning', 'topic', 'codes'].includes(a.kind);
    return `<input class="free" data-free="${esc(a.id)}" aria-label="직접 입력" placeholder="아는 대로 적어 주세요"`
      + ` value="${esc(d.text || '')}">${need
      ? `<p class="src" style="margin:6px 0 0">보내시면 어느 보기를 뜻하는지 읽어, 맞는지 한 번 더 보여 드립니다.</p>`
      : ''}`;
  }

  // ── 오른쪽: 쌓인 기록 ───────────────────────────────────────
  function buildHistory() {
    const d = S.steps.filter(s => s.status === 'done');
    return `<h2>쌓인 기록 ${d.length} / ${S.steps.length}</h2><p>다음 단계는 이 내용을 모두 받습니다.</p><dl>${
      d.map((s, i) => `<div class="${i === d.length - 1 ? 'new' : ''}"><dt>${i + 1}. ${esc(s.name)}</dt><dd>${
        esc(s.out)}</dd></div>`).join('')}</dl>${
      S.replaced ? `<p class="hist">답을 고치기 전의 기록 ${S.replaced}개도 따로 보관했습니다.</p>` : ''}`;
  }

  // ── 그리기 ──────────────────────────────────────────────────
  const LAYOUT = '<div id="s1-checks"></div><div class="s1-main"><ol class="rail box" id="s1-rail"></ol>'
    + '<div class="mid"><section class="work box" id="s1-work" aria-live="polite"></section>'
    + '<div id="s1-check"></div></div><aside class="acc box" id="s1-acc"></aside></div>';
  // 다시 그려도 쓰던 글의 초점과 목록을 내린 자리는 그대로 둔다
  function drawScreen() {
    if (!root || !S) return;
    const f = document.activeElement;
    const keep = f && f.dataset && f.dataset.free ? [f.dataset.free, f.selectionStart] : null;
    const ft = f && f.id === 's1-fixtext' ? f.selectionStart : null;
    if (!$('rail')) root.innerHTML = LAYOUT;
    const old = root.querySelector('.picks'), y = old ? old.scrollTop : 0;
    $('rail').innerHTML = buildRail();
    $('work').innerHTML = buildWork();
    $('acc').innerHTML = buildHistory();
    FinalCheck.draw(S, findShownIndex());
    const now = root.querySelector('.picks');
    if (now) now.scrollTop = y;
    if (ft !== null && $('fixtext')) {
      $('fixtext').focus();
      $('fixtext').setSelectionRange(ft, ft);
    }
    const e = keep && findFree(keep[0]);
    if (e) {
      e.focus();
      e.setSelectionRange(keep[1], keep[1]);
    }
  }
  const findFree = name => [...root.querySelectorAll('[data-free]')].find(x => x.dataset.free === name);
  function redrawScreen() {
    drawScreen();
    const w = root.querySelector('.win');
    if (w) w.classList.remove('in');
  }

  // ── 사람의 행동 ─────────────────────────────────────────────
  // 보낸 행동에는 보낸 때를 적는다. 같은 단추를 나중에 또 누른 것과, 한 번 누른 것이 두 번 배달된 것을 서버가 가린다
  async function sendAction(action) {
    sending = true;
    redrawScreen();
    try {
      await send({...action, at: Date.now()});
    } catch (e) {
      sending = false;
      redrawScreen();
      throw e;
    }
  }
  const tryAction = action => sendAction(action).then(() => true, () => false);  // 못 보낸 까닭은 바깥 화면이 적는다

  function tipBox() {
    let t = document.querySelector('.s1-tip');
    if (!t) {
      t = document.createElement('div');
      t.className = 's1-tip';
      t.setAttribute('role', 'tooltip');
      t.hidden = true;
      document.body.appendChild(t);
    }
    return t;
  }
  function moveTip(e) {
    const b = e.target.closest && e.target.closest('[data-tip]'), t = tipBox();
    if (!b) {
      t.hidden = true;
      return;
    }
    t.textContent = b.dataset.tip;
    t.hidden = false;
    t.style.left = Math.min(e.clientX + 12, innerWidth - t.offsetWidth - 8) + 'px';
    const fits = e.clientY + t.offsetHeight + 22 <= innerHeight;
    t.style.top = (fits ? e.clientY + 14 : e.clientY - t.offsetHeight - 8) + 'px';
  }
  const findAsk = id => S.asks.find(x => x.id === id);
  // 네·아니요·모름·직접 입력 가운데 하나를 골랐다
  function chooseHow(id, how) {
    const a = findAsk(id), was = draft[a.id] || {}, d = {how, text: was.text || ''};
    if (a.kind === 'codes') d.value = {...a.fill, ...(was.value || {})};
    if (how === 'no' && a.kind === 'multi') d.value = [...(a.suggest || [])];
    if (how === 'no' && a.kind === 'single' && a.suggest !== null) {
      const o = a.options.filter(o => o.value !== 'unknown' && o.value !== a.suggest);
      if (o.length === 1) d.value = o[0].value;
    }
    draft[a.id] = d;
    redrawScreen();
    const f = findFree(a.id);
    if (f) f.focus();
  }
  function choosePick(id, pick) {
    const a = findAsk(id), o = a.options.find(o => String(o.value) === pick);
    draft[a.id] = {...(draft[a.id] || {}), how: 'no', value: o.value};
    redrawScreen();
  }
  function sayYesToPage() {
    S.asks.slice(page * PAGE, page * PAGE + PAGE).forEach(a => {
      if (a.suggest !== null && !a.alone) draft[a.id] = {how: 'yes', bulk: true};
    });
    redrawScreen();
  }
  function sendAnswers() {
    const out = {}, seenAs = {};
    S.asks.forEach(a => {
      const x = draft[a.id];
      seenAs[a.id] = a.mark;
      out[a.id] = {how: x.how, value: x.value, text: x.text || '', bulk: !!x.bulk};
    });
    return tryAction({do: 'answer', step: S.steps[curIndex()].id, answers: out, seen: seenAs});
  }
  const flipMember = (set, k) => set.has(k) ? set.delete(k) : set.add(k);
  // 이름이 붙은 단추가 하는 일
  const PRESS = {
    's1-back': () => {
      sel = null;
      drawScreen();
    },
    's1-fixno': () => {
      fixing = null;
      redrawScreen();
    },
    's1-fixgo': async () => {
      if (!await tryAction({do: 'fix', column: fixing.n, text: fixing.text})) return;
      fixing = null;
      sel = null;
    },
    's1-yesall': sayYesToPage,
    's1-go': sendAnswers,
    's1-again': () => tryAction({do: 'again'}),
    's1-without': () => tryAction({do: 'without'}),
    's1-redo': async d => {
      if (await tryAction({do: 'redo', step: d.step})) sel = null;
    },
  };
  function pressButton(e) {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    const d = b.dataset;
    if (d.i !== undefined) {
      sel = +d.i === curIndex() ? null : +d.i;
      drawScreen();
    } else if (d.more) {
      flipMember(open, d.more);
      redrawScreen();
    } else if (d.fix !== undefined) {
      fixing = {n: d.fix, text: d.was};
      redrawScreen();
      const f = $('fixtext');
      if (f) f.focus();
    } else if (d.pg) {
      page += +d.pg;
      redrawScreen();
    } else if (d.how) chooseHow(d.a, d.how);
    else if (d.pick !== undefined) choosePick(d.a, d.pick);
    else if (PRESS[b.id]) PRESS[b.id](d);
  }
  // 여럿을 고르는 질문의 체크 칸. '해당 없음'은 다른 것과 함께 고르지 않는다
  function changeCheckbox(e) {
    const d = e.target.dataset;
    if (d.chk === undefined) return;
    const a = findAsk(d.a), x = draft[a.id], v = a.options.find(o => String(o.value) === d.chk).value;
    let s = (x.value || []).filter(y => y !== v);
    if (e.target.checked) s = v === '__none__' ? [v] : [...s.filter(y => y !== '__none__'), v];
    x.value = s;
    redrawScreen();
  }
  function writeText(e) {
    if (e.target.id === 's1-fixtext') {
      fixing.text = e.target.value;
      return;
    }
    const c = e.target.dataset;
    if (c.code !== undefined) {
      draft[c.q].value[c.code] = e.target.value;
      redrawScreen();
      return;
    }
    if (!c.free) return;
    const x = draft[c.free], a = findAsk(c.free);
    x.text = e.target.value;
    if (a.kind !== 'meaning' && a.kind !== 'topic') delete x.value;
    redrawScreen();
  }
  function listenTo(el) {
    el.addEventListener('mousemove', moveTip);
    el.addEventListener('toggle', e => {
      const k = e.target.dataset && e.target.dataset.d;
      if (k) e.target.open ? open.add(k) : open.delete(k);
    }, true);
    el.addEventListener('click', pressButton);
    el.addEventListener('change', changeCheckbox);
    el.addEventListener('input', writeText);
  }
  async function markStep(one) {
    const review = await mark(one);
    if (S) {  // 새 화면 값이 오기 전에도 왼쪽 목록에 바로 보인다
      S.review = review;
      drawChecks();
    }
    return review;
  }
  function openScreen(el, how) {
    if (el === root) return;
    root = el;
    send = how.send;
    mark = how.mark;
    may = how.may || (() => true);
    covered = how.covered || (() => false);
    seen = '';
    root.classList.add('s1');
    listenTo(root);
    const openStep = i => {
      sel = i === curIndex() ? null : i;
      drawScreen();
    };
    FinalCheck.open({act: sendAction, mark: markStep, covered, see: openStep});
    drawScreen();
  }
  function clearScreen() {
    S = null;
    sel = null;
    draft = {};
    marks = {};
    key = '';
    seen = '';
    sending = false;
    fixing = null;
    FinalCheck.clear();
    if (root) root.innerHTML = '';
  }
  setInterval(() => {
    const t = S && $('sec');
    if (t) t.textContent = countWaited();
  }, 1000);
  return {open: openScreen, show: showView, clear: clearScreen};
})();
