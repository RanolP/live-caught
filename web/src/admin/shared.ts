export function object(v: unknown): Record<string, unknown> {
  if (!v || typeof v !== 'object' || Array.isArray(v)) throw new Error('Expected an object from the API');
  return Object.fromEntries(Object.entries(v));
}
export function rows(v: unknown): unknown[] { if (!Array.isArray(v)) throw new Error('Expected a list from the API'); return v; }
export function textValue(v: unknown): string { return typeof v === 'string' ? v : ''; }
export class ApiError extends Error {
  constructor(public status: number, public payload: unknown) { super(JSON.stringify(payload, null, 2)); }
}
export async function api(path: string, method = 'GET', data?: unknown): Promise<unknown> {
  const response = await fetch('/api' + path, {method, ...(data === undefined ? {} : {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)})});
  const payload: unknown = await response.json();
  if (!response.ok) throw new ApiError(response.status, payload);
  return payload;
}
export function el<K extends keyof HTMLElementTagNameMap>(tag: K, text = '') { const n = document.createElement(tag); n.textContent = text; return n; }
export function button(text: string, action: () => void) { const b = el('button', text); b.type = 'button'; b.onclick = action; return b; }
export function field(label: string, value = '', multiline = false) {
  const input = multiline ? el('textarea') : el('input'); input.value = value; input.name = label;
  const wrap = el('label', label); wrap.append(input); return {wrap, input};
}
export function title(v: unknown): string { if (typeof v === 'string') return v; return Object.values(object(v ?? {})).flat().filter(x => typeof x === 'string').join(' / '); }
export function safeLink(url: string): string { try { const u = new URL(url); return ['http:', 'https:'].includes(u.protocol) ? u.href : ''; } catch { return ''; } }
