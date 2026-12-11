// Regression: a leaf verdict must keep its array index; a root verdict must use [].
const result = document.getElementById('result');
async function check() {
  const page = await (await fetch('./index.html')).text();
  const parsed = new DOMParser().parseFromString(page, 'text/html');
  document.body.replaceChildren(...parsed.body.children);
  document.body.prepend(result);
  const record = {id:'work-test',title:{original:'Example',ko:['First','Second']},artists:{'artist-test':[]},sources:{original:'https://www.youtube.com/watch?v=abc'},externalLinks:{}};
  const artist = {id:'artist-test',name:{original:'Artist Example'}};
  const verdicts = new Map(), writes = [], hintWrites = [];
  function tree(value, path = []) {
    const entries = Array.isArray(value) ? value.map((v,i) => [i,v]) : value && typeof value === 'object' ? Object.entries(value) : [];
    if (!entries.length) return {status:verdicts.get(JSON.stringify(path)) ?? 'unreviewed',value,note:null,at:null};
    const nodes = entries.map(([key,value]) => [key,tree(value,[...path,key])]);
    const states = nodes.map(([,node]) => node.status);
    return {status:states.every(s => s === 'trusted') ? 'trusted' : states.includes('untrusted') ? 'untrusted' : states.every(s => s === 'unreviewed') ? 'unreviewed' : 'partial', children:Array.isArray(value) ? nodes.map(([,v])=>v) : Object.fromEntries(nodes)};
  }
  const data = Object.fromEntries(Object.entries(record).filter(([k]) => k !== 'id'));
  window.fetch = async (input, init = {}) => {
    const url = new URL(String(input), 'http://localhost');
    let payload;
    if (url.pathname === '/api/hints') { if (init.method === 'POST') hintWrites.push(JSON.parse(init.body)); payload = {items:[]}; }
    else if (url.pathname === '/api/artists') payload = [artist];
    else if (url.pathname === '/api/works') payload = [record];
    else if (url.pathname === '/api/works/work-test') payload = record;
    else if (url.pathname === '/api/reviews' && init.method === 'POST') {
      const body = JSON.parse(init.body); writes.push(body);
      verdicts.set(JSON.stringify(body.path), body.verdict); payload = {written:1,tree:tree(data)};
    } else if (url.pathname === '/api/reviews') payload = {target:'work:work-test',tree:tree(data)};
    else throw new Error('Unexpected request: '+url);
    return new Response(JSON.stringify(payload), {status:200});
  };
  await import('../src/admin/main.ts');
  async function until(predicate) {
    for (let i=0;i<100;i++) { if (predicate()) return; await new Promise(resolve=>setTimeout(resolve,5)); }
    throw new Error('UI did not settle: '+document.body.textContent);
  }
  await until(()=>document.querySelector('.results button'));
  document.querySelector('.results button').click();
  await until(()=>document.querySelector('.review-node'));
  if (!document.querySelector('.review-header').textContent.includes('Unreviewed')) throw new Error('Missing status');
  if (!document.body.textContent.includes('Artist Example')) throw new Error('Artist name unresolved');
  const leaf = [...document.querySelectorAll('.review-node')].find(n=>n.dataset.path === JSON.stringify(['title','ko',1]));
  leaf.querySelector('input').value = 'Check title';
  leaf.querySelector('button').click();
  await until(()=>writes.length===1 && document.getElementById('works').textContent.includes('Review saved'));
  const expected = {target:'work:work-test',path:['title','ko',1],verdict:'trusted',note:'Check title'};
  if (JSON.stringify(writes[0]) !== JSON.stringify(expected)) throw new Error('Wrong leaf payload: '+JSON.stringify(writes[0]));
  if (document.activeElement.dataset.unreviewedLeaf === undefined) throw new Error('Focus did not advance');
  document.querySelector('.review-node > .review-actions button:nth-child(2)').click();
  await until(()=>writes.length===2 && document.getElementById('works').textContent.includes('Whole record.'));
  if (writes[1].target !== 'work:work-test' || writes[1].path.length !== 0 || writes[1].verdict !== 'untrusted') throw new Error('Wrong root payload');
  document.querySelector('.review-node > .review-actions input').value = 'Not music';
  [...document.querySelectorAll('.review-header button')].find(b=>b.textContent === 'Not a song').click();
  await until(()=>writes.length===3);
  if (JSON.stringify(writes[2]) !== JSON.stringify({target:'work:work-test',path:[],verdict:'rejected',note:'Not music'})) throw new Error('Wrong reject payload');
  document.querySelector('textarea').value = 'Namuwiki keyword';
  [...document.querySelectorAll('button')].find(b=>b.textContent === 'Send hint').click();
  await until(()=>hintWrites.length === 1);
  if (JSON.stringify(hintWrites[0]) !== JSON.stringify({target:'work:work-test',text:'Namuwiki keyword'})) throw new Error('Wrong hint payload');
  result.textContent = 'PASS: leaf '+JSON.stringify(writes[0])+'; root '+JSON.stringify(writes[1])+'; resolved artist; next-leaf focus';
}
check().catch(error=>{result.textContent='FAIL: '+error; throw error;});
