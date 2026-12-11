import {api, ApiError, object, rows, textValue, title, el, button, field, safeLink} from './shared';
import {listGroundTruth} from './ground-truth';
const required = (id: string) => { const n = document.getElementById(id); if (!n) throw new Error('Missing ' + id); return n; };
const tabs = ['works', 'unrecovered', 'ground-truth', 'tuning', 'queue', 'duplicates'];
const names = ['Works', 'Unrecovered', 'Ground truth', 'Tuning', 'Queue', 'Duplicate candidates'];
const nav = required('tabs');
function show(id: string) {
  tabs.forEach((tab, i) => { required(tab).hidden = tab !== id; const b = nav.children[i]; if(tab === id) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
}
for (let i = 0; i < tabs.length; i++) nav.append(button(names[i], () => { show(tabs[i]); if(i === 1) void unrecovered(); if(i === 2) void listGroundTruth().catch(e => required('msg').textContent = String(e)); if(i === 3) void tuning(); if(i === 4) void queue(); if(i === 5) void duplicates(); }));
const works = required('works');
const search = field('Search works'), results = el('div'), editor = el('div'), status = el('pre');
status.setAttribute('role', 'status'); results.className = 'results';
const searchForm = el('form'), submitSearch = el('button', 'Search');
submitSearch.type = 'submit'; searchForm.append(search.wrap, submitSearch);
searchForm.onsubmit = e => { e.preventDefault(); void searchWorks(); };
const split = el('div'); split.className = 'split'; const aside = el('div');
aside.append(searchForm, results); split.append(aside, editor); works.append(el('h2', 'Works'), split, status);
let generation = 0;
let artists: Map<string, Record<string, unknown>> | undefined;
async function artistRecords() {
  if (!artists) artists = new Map(rows(await api('/artists?q=')).map(v => { const a = object(v); return [textValue(a.id), a]; }));
  return artists;
}
async function searchWorks() {
  try {
    const found = rows(await api('/works?q='+encodeURIComponent(search.input.value)));
    results.replaceChildren();
    for (const v of found) {
      const w = object(v);
      results.append(button(title(w.title) + ' / ' + (Array.isArray(w.artist_names) ? w.artist_names.join(', ') : ''), () => void openWork(textValue(w.id))));
    }
    if (!found.length) results.append(el('p', 'No works found.'));
  } catch(e) { status.textContent = String(e); }
}
type ReviewPath = (string | number)[];
type ReviewStatus = 'trusted' | 'untrusted' | 'partial' | 'unreviewed';
type ReviewNode = {status: ReviewStatus; note: string; children: Map<string | number, ReviewNode>};
function reviewNode(value: unknown): ReviewNode {
  const node = object(value), state = node.status;
  if (state !== 'trusted' && state !== 'untrusted' && state !== 'partial' && state !== 'unreviewed') throw new Error('Invalid review status');
  const children = new Map<string | number, ReviewNode>();
  if ('children' in node) {
    if (Array.isArray(node.children)) node.children.forEach((v, i) => children.set(i, reviewNode(v)));
    else for (const [k, v] of Object.entries(object(node.children))) children.set(k, reviewNode(v));
  }
  return {status: state, note: textValue(node.note), children};
}
function pathLabel(path: ReviewPath) { return path.length ? path.map(p => typeof p === 'number' ? '['+p+']' : p).join(' / ') : 'Whole record'; }
async function openWork(id: string, focusPath?: ReviewPath) { await openRecord('work', id, focusPath); }
async function openRecord(kind: 'work' | 'artist', id: string, focusPath?: ReviewPath) {
  const current = ++generation;
  show('works'); editor.replaceChildren(el('p', 'Loading record…')); status.textContent = '';
  try {
    // Artist search matches names only; the existing full-list endpoint supplies ID lookup.
    const names = await artistRecords();
    const record = kind === 'work' ? object(await api('/works/'+encodeURIComponent(id))) : names.get(id);
    if (!record) throw new Error('Artist not found: '+id);
    const target = kind+':'+id;
    const response = object(await api('/reviews?target='+encodeURIComponent(target)));
    const reviews = reviewNode(response.tree);
    if (current !== generation) return;
    const data = Object.fromEntries(Object.entries(record).filter(([k]) => k !== 'id' && k !== 'artist_names'));
    renderRecord(target, data, reviews, names, current, focusPath, response.rejected);
    if (kind === 'work') await researchDetail(id, current);
  } catch(e) { if (current === generation) { editor.replaceChildren(); status.textContent = String(e); } }
}
function renderRecord(target: string, data: Record<string, unknown>, reviews: ReviewNode, names: Map<string, Record<string, unknown>>, current: number, focusPath?: ReviewPath, rejected?: unknown) {
  editor.replaceChildren(el('h3', target.startsWith('work:') ? title(data.title) : title(data.name)), el('p', target));
  if (rejected) {
    const banner = el('p', 'Rejected: '+textValue(object(rejected).note)); banner.className = 'record-rejected'; editor.append(banner);
  }
  const hints = el('section'), hintLabel = el('label', 'Hint'), hintText = el('textarea'), hintList = el('div');
  hintLabel.append(hintText);
  async function loadHints() {
    try {
      const items = rows(object(await api('/hints?status=all&target='+encodeURIComponent(target))).items);
      if (current !== generation) return;
      hintList.replaceChildren();
      for (const value of items) {
        const item = object(value);
        hintList.append(el('p', (item.resolved_at ? 'Done: ' : 'Open: ')+textValue(item.text)), ...(item.resolved_at ? [el('p', textValue(item.result))] : []));
      }
    } catch(e) { if (current === generation) status.textContent = String(e); }
  }
  const sendHint = button('Send hint', () => void (async () => {
    sendHint.disabled = true;
    try {
      await api('/hints', 'POST', {target, text: hintText.value});
      if (current !== generation) return;
      hintText.value = ''; await loadHints();
    } catch(e) { if (current === generation) status.textContent = String(e); }
    finally { sendHint.disabled = false; }
  })());
  hints.append(hintLabel, sendHint, hintList); editor.append(hints); void loadHints();
  const tree = el('ul'); tree.className = 'review-tree';
  const controls: {path: ReviewPath; state: ReviewStatus; leaf: boolean; button: HTMLButtonElement}[] = [];
  function node(value: unknown, path: ReviewPath, review: ReviewNode): HTMLLIElement {
    const item = el('li'); item.className = 'review-node'; item.dataset.path = JSON.stringify(path);
    const header = el('div'); header.className = 'review-header';
    const label = el('strong', path.length ? String(path[path.length-1]) : 'Whole record');
    if (path.length === 2 && path[0] === 'artists' && typeof path[1] === 'string') {
      const artistId = path[1], artist = names.get(artistId);
      label.textContent = artist ? title(artist.name) : artistId;
      const link = el('a', 'Review artist'); link.href = '#artist='+encodeURIComponent(artistId);
      link.onclick = e => { e.preventDefault(); void openRecord('artist', artistId); }; header.append(link);
    }
    const badge = el('span', {trusted:'Trusted',untrusted:'Untrusted',partial:'Partly reviewed',unreviewed:'Unreviewed'}[review.status]);
    badge.className = 'review-status '+review.status; header.prepend(label, badge); item.append(header);
    const children: [string | number, unknown][] = Array.isArray(value) ? value.map((v,i) => [i,v]) : value !== null && typeof value === 'object' ? Object.entries(value) : [];
    if (!children.length) {
      const url = typeof value === 'string' ? safeLink(value) : '';
      if (url) {
        const link = el('a', String(value)); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer'; item.append(link);
        const u = new URL(url), video = u.searchParams.get('v');
        if (path[0] === 'sources' && ['youtube.com','www.youtube.com','m.youtube.com'].includes(u.hostname) && u.pathname === '/watch' && video && /^[\w-]+$/.test(video)) {
          const frame = el('iframe'); frame.title = 'Source preview: '+pathLabel(path); frame.src = 'https://www.youtube.com/embed/'+encodeURIComponent(video); frame.allowFullscreen = true; frame.loading = 'lazy'; item.append(frame);
        }
      } else item.append(el('pre', JSON.stringify(value)));
    }
    const actions = el('div'); actions.className = 'review-actions';
    const note = field('Note (optional)', review.note);
    const noteId = 'review-note-'+controls.length; note.input.id = noteId; note.wrap.htmlFor = noteId;
    async function judge(verdict: 'trusted' | 'untrusted' | 'rejected' | 'restored') {
      if (current !== generation) return;
      editor.querySelectorAll('button').forEach(b => b.disabled = true);
      status.textContent = '';
      try {
        await api('/reviews', 'POST', {target, path, verdict, note: note.input.value});
        const response = object(await api('/reviews?target='+encodeURIComponent(target)));
        const updated = reviewNode(response.tree);
        if (current !== generation) return;
        renderRecord(target, data, updated, names, current, undefined, response.rejected);
        status.textContent = 'Review saved: '+pathLabel(path)+'.';
        const next = editor.querySelector<HTMLButtonElement>('button[data-unreviewed-leaf]');
        if (next) next.focus();
        else editor.querySelector<HTMLButtonElement>('button')?.focus();
      } catch(e) { if (current === generation) status.textContent = String(e); }
      finally { if (current === generation) editor.querySelectorAll('button').forEach(b => b.disabled = false); }
    }
    const trusted = button('Trustworthy', () => void judge('trusted'));
    const untrusted = button('Not trustworthy', () => void judge('untrusted'));
    trusted.setAttribute('aria-label', 'Trustworthy: '+pathLabel(path)); untrusted.setAttribute('aria-label', 'Not trustworthy: '+pathLabel(path));
    trusted.setAttribute('aria-pressed', String(review.status === 'trusted')); untrusted.setAttribute('aria-pressed', String(review.status === 'untrusted'));
    if (!children.length && review.status === 'unreviewed') trusted.dataset.unreviewedLeaf = '';
    controls.push({path, state:review.status, leaf:!children.length, button:trusted});
    if (!path.length) header.append(button(rejected ? 'Restore' : target.startsWith('work:') ? 'Not a song' : 'Not an artist', () => void judge(rejected ? 'restored' : 'rejected')));
    actions.append(trusted, untrusted, note.wrap); item.append(actions);
    if (children.length) {
      const list = el('ul');
      for (const [key, v] of children) {
        const child = review.children.get(key);
        if (!child) throw new Error('Missing review node: '+pathLabel([...path,key]));
        list.append(node(v, [...path,key], child));
      }
      item.append(list);
    }
    return item;
  }
  tree.append(node(data, [], reviews)); editor.append(tree);
  if (focusPath) controls.find(c => JSON.stringify(c.path) === JSON.stringify(focusPath))?.button.focus();
}
async function queue() {
  const box = required('queue'); box.replaceChildren(el('h2', 'Queue'));
  const filter = el('select');
  for (const state of ['low', 'unidentified', 'unreviewed', 'untrusted', 'rejected', 'hints']) { const option = el('option', state === 'hints' ? 'Open hints' : state === 'unreviewed' ? 'Unreviewed' : state === 'rejected' ? 'Rejected' : 'Untrusted'); option.value = state; filter.append(option); }
  const label = el('label', 'Review status'); label.append(filter);
  const list = el('div'); list.className = 'results';
  box.append(label, button('Refresh queue', () => void load()), list);
  let request = 0;
  async function load() {
    const current = ++request;
    try {
      if (filter.value === 'low' || filter.value === 'unidentified') {
        const research = rows(await api('/research')).map(object);
        const works = rows(await api('/works?q=')).map(object);
        if (current !== request) return;
        list.replaceChildren();
        for (const work of works) {
          const r = research.find(r => r.id === work.id);
          if (filter.value === 'low' ? r?.confidence === 'low' : r?.verdict === 'unidentified' || object(work.title).original === null)
            list.append(button(title(work.title)+' / '+JSON.stringify(work.artist_names), () => void openWork(textValue(work.id))));
        }
        return;
      }
      const items = rows(object(await api(filter.value === 'hints' ? '/hints?status=open' : '/reviews/queue?status='+filter.value+'&limit=200')).items);
      if (current !== request) return;
      list.replaceChildren(...(filter.value === 'hints' ? [] : [el('p', 'Showing up to 200 fields.')]));
      for (const value of items) {
        const row = object(value), target = textValue(row.target), parts = filter.value === 'hints' ? [] : rows(row.path);
        const path: ReviewPath = parts.map(p => { if (typeof p !== 'string' && typeof p !== 'number') throw new Error('Invalid queue path'); return p; });
        const separator = target.indexOf(':'), kind = target.slice(0,separator), id = target.slice(separator+1);
        if (kind !== 'work' && kind !== 'artist') throw new Error('Invalid queue target');
        list.append(button(filter.value === 'hints' ? target+' / '+textValue(row.text) : target+' / '+pathLabel(path)+' / '+JSON.stringify(row.value), () => void openRecord(kind,id,path)));
      }
      if (!items.length) list.append(el('p', 'No fields in this queue.'));
    } catch(e) { if (current === request) list.replaceChildren(el('pre', String(e))); }
  }
  filter.onchange = () => void load(); await load();
}
async function unrecovered() {const box=required('unrecovered');box.replaceChildren(el('h2','Unrecovered'));try{for(const v of rows(await api('/unrecovered'))){const w=object(v);box.append(button(title(w.title)+' — '+textValue(w.reason),()=>void openWork(textValue(w.song_id))));}}catch(e){box.append(el('pre',String(e)));}}
async function tuning() {
  const box=required('tuning');box.replaceChildren(el('h2','Tuning'));
  try {
    const params=object(await api('/tuning/params')), form=el('form'), inputs:Record<string,HTMLInputElement|HTMLTextAreaElement>={};
    for(const [key,v] of Object.entries(params)){const spec=object(v);if(typeof spec.default !== 'number')continue;const f=field(key+' (default '+spec.default+')',String(spec.default));f.input.setAttribute('type','number');f.input.setAttribute('step',spec.type==='int'?'1':'any');f.input.required=true;inputs[key]=f.input;form.append(f.wrap);}
    const run=el('button','Run on dev');run.type='submit';form.append(run);box.append(form);
    form.onsubmit=e=>{e.preventDefault();run.disabled=true;void api('/tuning/runs','POST',{params:Object.fromEntries(Object.entries(inputs).map(([k,i])=>[k,Number(i.value)])),split:'dev'}).then(()=>tuning()).catch(e=>{box.append(el('pre',e instanceof ApiError&&e.status===501?'tuning backend not available':String(e)));run.disabled=false;});};
    const selected=new Set<string>(), comparison=el('div');comparison.className='comparison';
    for(const v of rows(await api('/tuning/runs'))){const r=object(v),id=textValue(r.id), label=el('label'), check=el('input');check.type='checkbox';check.onchange=()=>{if(check.checked)selected.add(id);else selected.delete(id);};const diff=Object.fromEntries(Object.entries(object(r.params??{})).filter(([k,v])=>!(k in params)||object(params[k]).default!==v));label.append(check, ' '+id+' / '+textValue(r.created)+' / params: '+JSON.stringify(diff)+' / scores: '+JSON.stringify(r.scores??{}));box.append(label);}
    box.append(button('Compare selected runs',()=>void(async()=>{comparison.replaceChildren();if(selected.size<2){comparison.append(el('p','Select at least two runs.'));return;}try{for(const id of selected){const r=object(await api('/tuning/runs/'+encodeURIComponent(id))),card=el('article');card.append(el('h3',id));for(const [key,v] of Object.entries(object(r.scores??{})))if(typeof v==='number')card.append(el('p',key+': '+v));// The tuning backend has no timeline schema yet; preserve its per-VOD payload verbatim for comparison.
card.append(el('h4','Per-VOD timelines'),el('pre',JSON.stringify(r.timelines??{},null,2)));comparison.append(card);}}catch(e){comparison.append(el('pre',e instanceof ApiError&&e.status===501?'tuning backend not available':String(e)));}})()),comparison);
  }catch(e){box.append(el('pre',e instanceof ApiError&&e.status===501?'tuning backend not available':String(e)));}
}
show('works');void searchWorks();
if (location.hash.startsWith('#gt')) (nav.children[2] as HTMLButtonElement).click();

function evidenceLine(value: string) {
  const line = el('p');
  const match = value.match(/^https?:\/\/[^\s]+/);
  const url = match ? safeLink(match[0]) : '';
  if (url) { const link = el('a', match![0]); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer'; line.append(link, document.createTextNode(value.slice(match![0].length))); }
  else line.textContent = value;
  return line;
}
async function researchDetail(id: string, current: number) {
  const research = rows(await api('/research')).map(object).find(r => r.id === id);
  const relations = rows(await api('/relations')).map(object).filter(r => r.from === id || r.to === id);
  if (current !== generation) return;
  const section = el('section'); section.append(el('h3', 'Research'));
  if (research) {
    section.append(el('p', 'Confidence: '+textValue(research.confidence)+' / '+textValue(research.verdict)), el('p', textValue(research.note)));
    for (const value of rows(research.evidence)) section.append(evidenceLine(textValue(value)));
    const old = el('details'); old.append(el('summary', 'Old sources'), el('pre', JSON.stringify(research.old_sources, null, 2))); section.append(old);
  }
  for (const relation of relations) { const other = textValue(relation.from === id ? relation.to : relation.from); section.append(button(textValue(relation.kind)+': '+other, () => void openWork(other))); }
  editor.prepend(section);
}
async function duplicates() {
  const box = required('duplicates'); box.replaceChildren(el('h2', 'Duplicate candidates'));
  try {
    const candidates = rows(await api('/dupe_candidates')).map(object);
    const works = rows(await api('/works?q=')).map(object);
    for (const candidate of candidates) {
      const pair = el('section'); pair.append(evidenceLine(textValue(candidate.url)), el('p', textValue(candidate.reason)));
      const columns = el('div'); columns.className = 'split';
      for (const id of [candidate.a, candidate.b]) {
        const work = works.find(w => w.id === id); const side = el('div');
        side.append(button(work ? title(work.title) : textValue(id), () => void openWork(textValue(id))));
        if (work) side.append(el('p', JSON.stringify(work.artist_names)), el('pre', JSON.stringify(work.sources, null, 2)));
        for (const verdict of ['trusted', 'untrusted', 'rejected']) side.append(button(verdict, () => void api('/reviews', 'POST', {target:'work:'+textValue(id), path:[], verdict}).then(() => { side.append(el('p', 'Saved: '+verdict)); }).catch(e => { side.append(el('pre', String(e))); })));
        columns.append(side);
      }
      pair.append(columns); box.append(pair);
    }
  } catch(e) { box.append(el('pre', String(e))); }
}
