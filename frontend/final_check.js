/* 최종 확인 — 세부 단계마다 '문제없음 / 고칠 것 있음'을 받고, 모두 확인해야 주제로 넘어가게 한다.
   FinalCheck.open({act, mark, see, covered}) 한 번, 화면을 그릴 때마다 FinalCheck.draw(화면 값, 보고 있는 단계의 차례).
     act(행동): 진단하는 쪽에 시킨다. 결과는 다음 화면 값으로 온다. 보내지 못하면 까닭(Error)을 던진다.
     mark(확인): 확인 하나를 적고 새 확인 값을 돌려받는다.
     see(차례): 그 단계를 화면에 연다.
     covered(): 다른 팝업에 글을 적는 중이면 참. 그동안은 팝업을 띄우지 않는다.
   그리는 자리: #s1-checks(위 띠), #s1-check(보고 있는 단계의 확인 칸). 팝업은 스스로 만든다.
   글을 쓰는 동안 칸이 다시 그려지면 한글 조합이 끊긴다. 그래서 달라졌을 때만 그리고, 쓰는 글은 그대로 둔다. */
const FinalCheck = (() => {
  const HTML_SIGNS = {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'};
  const esc = s => String(s ?? '').replace(/[&<>"']/g, m => HTML_SIGNS[m]);
  const DONE = ['ok', 'fix', 'told'];
  const SAY = {
    ok: ['문제없음', 'good'],
    fix: ['고칠 것 적음', 'edit'],
    told: ['적은 말을 2·3단계에 전함', 'good'],
    none: ['아직 확인 안 함', 'bad'],
    empty: ['고칠 내용을 적어 주세요', 'bad'],
    changed: ['결과가 바뀜. 다시 확인', 'bad'],
  };
  let act, mark, see, covered, S = null, at = 0, ready = false;
  let notes = {}, picked = {}, timers = {}, drawn = {};
  let open = false, waited = false, rewriting = false, skipped = new Set();
  let sent = null, doing = '', error = '', line = Promise.resolve();

  const listSteps = () => Object.keys(S.review.steps);
  const findStep = id => S.steps.find(s => s.id === id);
  const isFinished = id => findStep(id).status === 'done';
  const noteOf = id => notes[id] ?? S.review.steps[id].note;
  const stateOf = id => {
    const now = S.review.steps[id].state, pick = picked[id];
    if (!pick || pick === now || (pick === 'fix' && now === 'empty')) return now;
    return pick === 'fix' ? (noteOf(id).trim() ? 'fix' : 'empty') : 'ok';
  };
  const isFix = id => ['fix', 'empty'].includes(stateOf(id));
  const listUnchecked = () => listSteps().filter(id => !DONE.includes(stateOf(id)));
  const toFix = () => listSteps().filter(id => stateOf(id) === 'fix');
  const realFixes = () => S.review.fixes.filter(f => f.kind !== 'note');
  const describeWork = () => S.busy ? S.busy.say : sent === S.version && !S.stopped ? doing : '';

  // ── 보내기 ──────────────────────────────────────────────────
  async function saveCheck(id, state) {
    clearTimeout(timers[id]);
    timers[id] = 0;
    picked[id] = state;
    if (state === 'fix') notes[id] = noteOf(id);
    drawReview(S, at);
    try {
      const check = {step: id, state, note: state === 'fix' ? notes[id] : '', seen: S.review.seen[id]};
      line = line.catch(() => {}).then(() => mark(check));  // 겹치지 않게 하나씩 보낸다
      S.review = await line;
      error = '';
    } catch (e) {
      error = e.message;
    }
    delete picked[id];
    drawReview(S, at);
  }
  // 시킨 일은 뒤에서 돈다. 화면 값이 새로 올 때까지 단추를 잠근다
  async function askRunner(action, words) {
    doing = words;
    sent = S.version;
    error = '';
    drawReview(S, at);
    for (const id of Object.keys(timers)) if (timers[id]) await saveCheck(id, 'fix');
    try {
      if (!error) {
        await act(action);
        return;
      }
    } catch (e) {
      error = e.message;
    }
    sent = null;
    drawReview(S, at);
  }

  // ── 단계 하나의 확인 ────────────────────────────────────────
  const buildPair = (id, where) => {
    const ok = ['ok', 'told'].includes(stateOf(id)) ? 'on' : '', fix = isFix(id);
    return `<button class="fcb ok ${ok}" aria-pressed="${
      stateOf(id) === 'ok'}" data-fc="ok" data-id="${id}">문제없음</button>
    <button class="fcb fix ${fix ? 'on' : ''}" aria-pressed="${
      fix}" data-fc="fix" data-id="${id}" data-where="${where}">고칠 것 있음</button>`;
  };
  const NOTE_HINT = "무엇을 어떻게 고칠지 적어 주세요. 예: '등급'은 회원 등급이 아니라 제품 등급입니다";
  const buildNoteBox = (id, where) => {
    if (!isFix(id)) return '';
    return `<textarea class="fc-in" id="fc-${where}-${id}" data-note="${
      id}" maxlength="1000" aria-label="고칠 내용" placeholder="${NOTE_HINT}">${esc(noteOf(id))}</textarea>`
      + `<p class="fc-s">적으면 저절로 저장됩니다. 14개 확인이 끝나면 모아서 고칩니다.</p>`;
  };
  const buildTag = id => {
    const [text, tone] = SAY[stateOf(id)];
    return `<span class="fc-t ${tone}">${text}</span>`;
  };
  function buildStepBox(id) {
    return `<div class="fcx ${DONE.includes(stateOf(id)) ? '' : 'bad'}"><div class="h"><b>이 단계의 결과가 맞나요?</b>${
      buildPair(id, 'step')}${buildTag(id)}</div>${buildNoteBox(id, 'step')}${
      error ? `<p class="fc-t bad" role="alert">${esc(error)}</p>` : ''}</div>`;
  }

  // ── 위 띠 ───────────────────────────────────────────────────
  function describeProgress(left, waiting) {
    if (S.finished) return '모두 확인하고 주제를 정했습니다.';
    if (S.stopped && realFixes().length) return '고친 뒤에 진단이 멈췄습니다. 고친 것을 거둘 수 있습니다.';
    const fixes = toFix().length;
    if (!left.length) return fixes ? `고칠 것을 적은 단계가 ${fixes}개 있습니다.` : '모두 확인했습니다.';
    if (S.review.waiting) {
      return `아직 확인하지 않은 단계가 ${left.length}개 있습니다. 모두 확인해야 주제 선정으로 넘어갑니다.`;
    }
    if (waiting) return `끝난 단계 가운데 ${waiting}개를 아직 확인하지 않았습니다. 지금 확인해 두셔도 됩니다.`;
    return S.review.total > left.length
      ? '끝난 단계는 모두 확인했습니다. 나머지는 끝나는 대로 확인해 주세요.'
      : '단계가 끝나는 대로 확인해 주세요. 지금 하셔도, 나중에 하셔도 됩니다.';
  }
  function buildStripButton() {
    if (S.finished) return '';
    const asked = S.steps.findIndex(s => s.status === 'ask');
    if (asked >= 0 && asked !== at) {
      return `<button class="fcb fix on r" data-fc="see" data-id="${S.steps[asked].id}">질문에 답하기</button>`;
    }
    if (!S.review.waiting && !realFixes().length) return '';
    return `<button class="fcb r" data-fc="open">${S.review.waiting ? '최종 확인 열기' : '고친 것 보기'}</button>`;
  }
  function buildStrip() {
    const left = listUnchecked(), {total, waiting} = S.review, late = left.filter(isFinished).length;
    const bad = !S.finished && left.length > 0 && (waiting || late > 0);
    const bar = listSteps().map((id, i) => {
      const done = isFinished(id), [text, tone] = SAY[stateOf(id)], name = esc(findStep(id).name);
      return `<button class="${done ? 'fc-' + tone : ''}" data-fc="see" data-id="${id}" ${
        done ? '' : 'disabled'} title="${i + 1}. ${name}: ${done ? text : '진단 전'}" aria-label="${
        i + 1}번 ${name}">${i + 1}</button>`;
    }).join('');
    return `<div class="fcs ${bad ? 'bad' : ''}" role="status"><span>확인 <b class="n">${
      total - left.length}/${total}</b></span><span class="bar">${bar}</span><span class="m">${
      describeProgress(left, late)}</span>${buildStripButton()}</div>`;
  }

  // ── 팝업 ────────────────────────────────────────────────────
  // 고칠 것 하나. undo: 이미 고친 것이라 거둘 수 있다
  function buildFix(f, undo, busy) {
    const out = skipped.has(f.about);
    const undoButton = text =>
      `<button class="fcb" data-fc="undo" data-about="${esc(f.about)}" ${busy ? 'disabled' : ''}>${text}</button>`;
    let body;
    if (f.kind === 'note') {
      body = `<div class="ba"><p>${esc(f.value)}</p>${undo ? undoButton('전하지 않기') : ''}</div>`;
    } else if (f.why_not) {
      body = `<p>${esc(f.after || f.value)}</p><p class="fc-t bad">고칠 수 없습니다: ${esc(f.why_not)}</p>`;
    } else {
      const button = undo
        ? undoButton('이 수정 취소')
        : `<button class="fcb" data-fc="skip" data-about="${esc(f.about)}" aria-pressed="${out}">${
          out ? '다시 넣기' : '잘못 읽음, 빼기'}</button>`;
      body = `<div class="ba"><span>${esc(f.before || '모름')}</span>→<span class="to">${
        esc(f.after)}</span>${button}</div>`;
    }
    const tone = f.why_not ? 'no' : out && !undo ? 'off' : '';
    return `<div class="fcp ${tone}"><p><b>${esc(f.title)}</b></p>${body}</div>`;
  }
  const buildGoButton = (fc, text, busy) =>
    `<button class="fcb go" data-fc="${fc}" ${busy ? 'disabled' : ''}>${esc(busy) || text}</button>`;
  // 적은 글을 어떻게 읽었는지 보이고, 고쳐도 되는지 묻는다
  function buildPlanPage(busy) {
    const plan = S.review.plan, real = plan.filter(f => f.kind !== 'note'), told = plan.filter(f => f.kind === 'note');
    const fixable = real.filter(f => !f.why_not && !skipped.has(f.about)).length;
    return {
      lead: '적으신 글을 이렇게 읽었습니다. 맞는지 봐 주세요. 아직 고치지 않았습니다.',
      body: real.map(f => buildFix(f)).join('') + `<h3>적으신 그대로 2·3단계에도 전합니다</h3>`
        + told.map(f => buildFix(f)).join(''),
      foot: `<button class="fcb" data-fc="rewrite">다시 적기</button>`
        + buildGoButton('apply', fixable ? `맞습니다. ${fixable}개를 고칩니다` : '맞습니다. 적은 말만 전합니다', busy),
    };
  }
  // 단계마다 결과가 맞는지 묻는다
  function buildCheckPage(busy) {
    const {fixes, total} = S.review, left = listUnchecked().length, count = toFix().length;
    const changed = listSteps().filter(id => stateOf(id) === 'changed').length;
    const rows = listSteps().map((id, i) => `<div class="fcl"><div class="h"><span class="no fc-${
      SAY[stateOf(id)][1]}">${i + 1}</span><button class="nm" data-fc="see" data-id="${id}"><u>${
      esc(findStep(id).name)}</u><small>${buildTag(id)}</small></button>${buildPair(id, 'pop')}</div>${
      buildNoteBox(id, 'pop')}</div>`).join('');
    const past = fixes.length
      ? `<h3>지금까지 고친 것과 2·3단계에 전하는 말</h3>${fixes.map(f => buildFix(f, true, busy)).join('')}`
      : '';
    let foot = buildGoButton('pass', '주제 선정으로 넘어가기', busy);
    if (count) foot = buildGoButton('read', `고칠 것 ${count}개 모아서 고치기`, busy);
    if (left) {
      const done = `${total - left}/${total}`;
      foot = `<button class="fcb go bad" disabled>아직 ${left}개를 확인하지 않았습니다 (${done})</button>`;
    }
    return {
      lead: changed
        ? `결과가 바뀐 단계가 ${changed}개 있습니다. 다시 확인해 주세요.`
        : '단계마다 결과가 맞는지 골라 주세요. 단계 이름을 누르면 그 결과를 볼 수 있습니다.',
      body: rows + past,
      foot,
    };
  }
  const buildUndoPage = busy => ({
    lead: '고친 것을 거두면 고치기 전의 답으로 다시 진단합니다.',
    body: S.review.fixes.map(f => buildFix(f, true, busy)).join(''),
    foot: '',
  });
  function buildPopup() {
    const {waiting, plan, total} = S.review, busy = describeWork();
    const page = !waiting ? buildUndoPage(busy)
      : plan.length > 0 && !rewriting ? buildPlanPage(busy) : buildCheckPage(busy);
    const wrong = error || S.notice && !busy
      ? `<span class="fc-t bad" role="alert">${esc(error || S.notice)}</span>`
      : '';
    return `<div class="in"><header><h2>최종 확인 ${total - listUnchecked().length}/${total}</h2><p>${
      page.lead}</p></header><div class="body">${page.body}</div><footer>${
      wrong}<button class="fcb" data-fc="close">닫고 결과 보기</button>${page.foot}</footer></div>`;
  }

  // ── 그리기 ──────────────────────────────────────────────────
  // 이미 있는 자리의 내용이 달라졌을 때만 바꾼다. 쓰던 글의 초점과 내린 자리는 그대로 둔다
  function putOnce(place, html, key) {
    if (!place || (drawn[place.id] === key && place.childElementCount)) return;
    const f = document.activeElement;
    const mine = place.contains(f) && f.dataset && f.dataset.note ? [f.id, f.selectionStart, f.selectionEnd] : null;
    const scroll = place.querySelector('.body'), y = scroll ? scroll.scrollTop : 0;
    place.innerHTML = html;
    drawn[place.id] = key;
    const now = place.querySelector('.body');
    if (now) now.scrollTop = y;
    const back = mine && document.getElementById(mine[0]);
    if (back) {
      back.focus();
      back.setSelectionRange(mine[1], mine[2]);
    }
  }
  // 상태가 같으면 다시 그리지 않는다. 쓰는 중인 글은 열쇠에 넣지 않는다
  const keyOf = more => JSON.stringify(
    [
      S.steps.map(s => s.status), S.review, listSteps().map(stateOf), S.stopped, S.notice, S.finished, describeWork(),
      rewriting, [...skipped], error, more,
    ],
    (k, v) => k === 'note' || k === 'seen' ? undefined : v,
  );
  function forgetSavedNotes() {  // 저장되지 않은 글은 남긴다
    for (const id of Object.keys(notes)) {
      if (S.review.steps[id].note === notes[id].trim()) delete notes[id];
    }
  }
  function drawReview(state, index) {
    S = state;
    at = index;
    const top = document.getElementById('s1-checks');
    if (!S || !top) {
      hidePopup();
      return;
    }
    if (S.review.waiting && !waited) open = true;  // 주제 앞의 단계가 모두 끝나면 한 번 저절로 연다
    if (waited && !S.review.waiting) {
      open = false;
      forgetSavedNotes();
    }
    waited = S.review.waiting;
    putOnce(top, buildStrip(), keyOf(at));
    const now = S.steps[at], shown = now && now.status === 'done' && S.review.steps[now.id] && !S.finished;
    putOnce(document.getElementById('s1-check'), shown ? buildStepBox(now.id) : '<span></span>', keyOf(now && now.id));
    const pop = document.getElementById('s1-final');
    if (open && !covered() && (S.review.waiting || realFixes().length) && !S.finished) {
      putOnce(pop, buildPopup(), keyOf('pop'));
      if (!pop.open) pop.showModal();
    } else if (pop.open) pop.close();
  }
  // 그릴 자리가 사라졌으면 팝업만 남아 다음 화면을 덮지 않게 한다
  function hidePopup() {
    const pop = document.getElementById('s1-final');
    if (pop && pop.open) pop.close();
  }

  // ── 사람의 행동 ─────────────────────────────────────────────
  const PRESS = {
    ok: ({id}) => saveCheck(id, 'ok'),
    fix: async ({id, where}) => {
      await saveCheck(id, 'fix');
      const t = document.getElementById(`fc-${where}-${id}`);
      if (t) t.focus();
    },
    see: ({id}) => {
      open = false;
      see(S.steps.findIndex(s => s.id === id));
    },
    open: () => {
      open = true;
      error = '';
      drawReview(S, at);
    },
    close: () => {
      open = false;
      error = '';
      drawReview(S, at);
    },
    rewrite: () => {
      rewriting = true;
      drawReview(S, at);
    },
    read: () => {
      rewriting = false;
      skipped.clear();
      askRunner({do: 'review'}, '적으신 글을 읽고 있습니다.');
    },
    skip: ({about}) => {
      skipped.has(about) ? skipped.delete(about) : skipped.add(about);
      drawReview(S, at);
    },
    apply: () => askRunner({do: 'apply', skip: [...skipped]}, '고치고 있습니다.'),
    pass: () => askRunner({do: 'pass'}, '주제로 넘어가고 있습니다.'),
    undo: ({about}) => askRunner({do: 'undo', about}, '거두고 있습니다.'),
  };
  function pressButton(e) {
    const b = e.target.closest && e.target.closest('[data-fc]');
    if (b && !b.disabled) PRESS[b.dataset.fc](b.dataset);
  }
  function writeNote(e) {
    const id = e.target.dataset && e.target.dataset.note;
    if (!id) return;
    notes[id] = e.target.value;
    clearTimeout(timers[id]);
    timers[id] = setTimeout(() => saveCheck(id, 'fix'), 700);
  }
  function openReview(use) {
    ({act, mark, see, covered} = use);
    if (ready) return;
    ready = true;
    const pop = document.createElement('dialog');
    pop.className = 's1 fcd';
    pop.id = 's1-final';
    pop.setAttribute('aria-label', '최종 확인');
    document.body.appendChild(pop);
    // Esc 로 닫은 것. 스스로 닫을 때 늦게 오는 close 로는 끄지 않는다
    pop.addEventListener('cancel', () => {
      open = false;
    });
    document.addEventListener('click', pressButton);
    document.addEventListener('input', writeNote);
  }
  function clearReview() {
    Object.values(timers).forEach(clearTimeout);
    S = null;
    notes = {};
    picked = {};
    timers = {};
    drawn = {};
    open = waited = rewriting = false;
    skipped.clear();
    sent = null;
    error = '';
    hidePopup();
  }
  // 왼쪽 단계 목록에 적을 말
  function buildLabel(state, id) {
    S = state;
    if (!S.review.steps[id] || !isFinished(id) || S.finished) return '';
    const [text, tone] = SAY[stateOf(id)];
    return `<small class="${tone}">${text}</small>`;
  }
  return {open: openReview, draw: drawReview, label: buildLabel, hide: hidePopup, clear: clearReview};
})();
