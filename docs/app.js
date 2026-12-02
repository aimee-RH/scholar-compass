const $ = (sel) => document.querySelector(sel);
const thread = $('#thread');
const traceList = $('#trace-list');
const chips = $('#chips');
const input = $('#input');
const send = $('#send');
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const ORD = ['first', 'second', 'third'];
let turn = 0;
let busy = false;

const START = [
  ['Who works on trustworthy AI?', 'semantic search'],
  ['Tell me about the first one', 'resolves “the first one” from the last answer'],
  ['What does Morgan work on?', 'two Morgans, so it asks you to pick'],
  ['Compare Ava Morgan and Leo Park', 'analysis'],
];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function promptButton(label, prompt, cls = 'chip') {
  const b = el('button', cls, label);
  b.type = 'button';
  b.dataset.prompt = prompt;
  return b;
}

function showStart() {
  thread.replaceChildren();
  const box = el('div', 'empty');
  box.append(el('p', 'empty-title', 'Try these in order'));
  const ol = el('ol', 'script');
  START.forEach(([q, note]) => {
    const li = el('li');
    li.append(promptButton(q, q, 'script-q'), el('small', null, note));
    ol.append(li);
  });
  box.append(ol);
  thread.append(box);
  traceList.replaceChildren(el('p', 'trace-empty', 'Each question gets one routing decision: task type, rewritten references and entities come back from a single structured call, then one LangGraph handler runs.'));
  setChips([]);
}

function setChips(list) {
  chips.replaceChildren(...list.map(([label, prompt]) => promptButton(label, prompt)));
  chips.hidden = !list.length;
}

function scrollDown() {
  thread.scrollTo({top: thread.scrollHeight, behavior: reduceMotion ? 'auto' : 'smooth'});
}

function addUser(text) {
  const row = el('div', 'msg user');
  row.append(el('p', 'bubble', text));
  thread.append(row);
}

function addPending() {
  const row = el('div', 'msg bot pending');
  row.append(el('span', 'dots'));
  thread.append(row);
  scrollDown();
  return row;
}

function profileCard(p, opts = {}) {
  const card = el('article', 'profile' + (opts.compact ? ' compact' : ''));
  const head = el('div', 'p-head');
  if (opts.index != null) head.append(el('span', 'p-num', String(opts.index + 1)));
  head.append(el('span', 'av', p.name.split(' ').map((w) => w[0]).join('')));
  const who = el('div');
  who.append(el('h3', null, p.name), el('p', 'focus', p.focus));
  head.append(who);
  card.append(head);
  if (opts.compact) {
    card.append(el('p', 'approach', p.approach));
    if (opts.index != null) card.append(promptButton('Ask about this one →', `Tell me about the ${ORD[opts.index]} one`, 'text-btn'));
  } else {
    const dl = el('dl', 'facts');
    const add = (k, v) => { const d = el('div'); d.append(el('dt', null, k), el('dd', null, v)); dl.append(d); };
    add('Approach', p.approach);
    add('Papers', `${p.papers} (made up)`);
    add('Recent', p.recent.join(' · '));
    add('Co-authors here', p.coauthors.length ? p.coauthors.join(', ') : 'none in this preview');
    card.append(dl);
  }
  return card;
}

function renderReply(reply) {
  const row = el('div', 'msg bot');
  const body = el('div', 'answer');
  if (reply.type === 'list') {
    body.append(el('p', null, `${reply.hits.length === 1 ? 'One profile matches' : `${reply.hits.length} profiles match`}. Ask about one by number.`));
    reply.hits.forEach((p, i) => body.append(profileCard(p, {compact: true, index: i})));
  } else if (reply.type === 'profile') {
    body.append(profileCard(reply.profile));
  } else if (reply.type === 'clarify') {
    body.append(el('p', null, `${reply.candidates.length} authors are called “${reply.candidates[0].name.split(' ')[1]}”. Which one do you mean?`));
    const list = el('div', 'candidates');
    reply.candidates.forEach((p, i) => {
      const b = promptButton('', String(i + 1), 'candidate');
      b.append(el('b', null, `${i + 1}  ${p.name}`), el('small', null, `${p.focus} · ${p.papers} papers`));
      list.append(b);
    });
    body.append(list);
  } else if (reply.type === 'compare') {
    const [a, b] = reply.pair;
    const table = el('table', 'compare');
    const head = el('tr');
    head.append(el('th'), el('th', null, a.name), el('th', null, b.name));
    const thead = el('thead'); thead.append(head);
    const tbody = el('tbody');
    [['Focus', 'focus'], ['Approach', 'approach'], ['Papers', 'papers']].forEach(([label, key]) => {
      const tr = el('tr');
      tr.append(el('th', null, label), el('td', null, String(a[key])), el('td', null, String(b[key])));
      tbody.append(tr);
    });
    table.append(thead, tbody);
    body.append(table);
    const shared = a.coauthors.includes(b.name) ? `They have co-authored in this made-up data, so a joint project could be worth asking about.` : `They have not co-authored here.`;
    body.append(el('p', 'muted', shared));
  } else {
    body.append(el('p', null, reply.text));
  }
  row.append(body);
  return row;
}

function fmt(value) {
  if (Array.isArray(value)) return value.map(fmt).join(', ');
  if (value && typeof value === 'object') {
    if (value.name) {
      let s = value.name;
      if (value.author_id) s += ` (${value.author_id})`;
      if (value.candidates) s += ` → ${value.candidates.length} candidates`;
      if (value.original_expression) s += ` ← “${value.original_expression}”`;
      return s;
    }
    return Object.entries(value).map(([k, v]) => `${k}: ${fmt(v)}`).join('; ');
  }
  return String(value);
}

function renderTrace(message, result) {
  traceList.querySelector('.trace-empty')?.remove();
  traceList.querySelectorAll('.turn').forEach((t) => t.classList.add('old'));
  const box = el('div', 'turn');
  const top = el('div', 'turn-top');
  top.append(el('span', 'turn-n', `Turn ${turn}`), el('span', result.fastPath ? 'tag fast' : 'tag', result.fastPath ? 'fast path · no LLM call' : '1 router call'));
  box.append(top, el('p', 'turn-q', `“${message}”`));
  const path = el('div', 'path');
  path.append(el('span', result.fastPath ? 'node skip' : 'node', result.fastPath ? 'session state' : 'route_query'), el('span', 'arrow', '→'), el('span', 'node on', result.handler));
  box.append(path);
  const kv = el('dl', 'kv');
  const r = result.routing;
  const rows = [
    ['task_type', r.task_type],
    ['resolved_query', r.resolved_query !== message ? r.resolved_query : null],
    ['has_coreference', r.has_coreference ? 'true' : null],
    ['ambiguity_reason', r.ambiguity_reason],
    ['entities.authors', r.entities?.authors?.length ? r.entities.authors : null],
    ['entities.topics', r.entities?.topics?.length ? r.entities.topics : null],
    ['suggested_tools', r.suggested_tools],
    ['query_shape', r.query_shape],
    ['routing_confidence', r.routing_confidence],
  ];
  rows.filter(([, v]) => v != null).forEach(([k, v]) => {
    const d = el('div');
    d.append(el('dt', null, k), el('dd', k === 'task_type' ? 'tt' : null, fmt(v)));
    kv.append(d);
  });
  box.append(kv);
  traceList.prepend(box);
  $('#turns').textContent = `${turn} turn${turn === 1 ? '' : 's'}`;
}

function nextChips(result) {
  const t = result.reply.type;
  if (t === 'list') return [['Tell me about the first one', 'Tell me about the first one'], ['What does Morgan work on?', 'What does Morgan work on?']];
  if (t === 'clarify') return [['1', '1'], ['the second one', 'the second one']];
  if (t === 'profile') return [['Compare Ava Morgan and Leo Park', 'Compare Ava Morgan and Leo Park'], ['Who works on medical imaging?', 'Who works on medical imaging?']];
  if (t === 'compare') return [['Who works on graph learning?', 'Who works on graph learning?'], ['What does Morgan work on?', 'What does Morgan work on?']];
  return START.slice(0, 2).map(([q]) => [q, q]);
}

async function ask(message) {
  message = message.trim();
  if (!message || busy) return;
  busy = true;
  send.disabled = true;
  input.value = '';
  thread.querySelector('.empty')?.remove();
  addUser(message);
  const pending = addPending();
  const result = respond(message);
  turn += 1;
  if (!reduceMotion) await new Promise((r) => setTimeout(r, result.fastPath ? 160 : 520));
  pending.replaceWith(renderReply(result.reply));
  renderTrace(message, result);
  setChips(nextChips(result));
  scrollDown();
  busy = false;
  send.disabled = false;
  input.focus({preventScroll: true});
}

$('#composer').addEventListener('submit', (e) => { e.preventDefault(); ask(input.value); });
document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-prompt]');
  if (b) ask(b.dataset.prompt);
});
$('#reset').addEventListener('click', () => {
  resetSession();
  turn = 0;
  $('#turns').textContent = '0 turns';
  showStart();
  input.focus();
});

showStart();
