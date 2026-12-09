"""DOM observation only. Actions use Playwright's native actionability checks."""

COLLECT = r"""(limit) => {
  const nodes = [], records = [];
  const tidy = s => (s || '').replace(/\s+/g, ' ').trim().slice(0, 220);
  const visible = e => {
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
  };
  const role = e => e.getAttribute('role') || ({BUTTON:'button', A:'link',
    TEXTAREA:'textbox', SELECT:'combobox', SUMMARY:'button', OPTION:'option'}[e.tagName]) ||
    (e.tagName === 'INPUT' ? ({checkbox:'checkbox', radio:'radio', range:'slider',
      button:'button', submit:'button', reset:'button', file:'file'}[e.type] || 'textbox') :
      e.isContentEditable ? 'textbox' : 'control');
  const name = e => {
    const labelled = (e.getAttribute('aria-labelledby') || '').split(/\s+/)
      .map(id => e.getRootNode().getElementById?.(id)?.textContent || '').join(' ').trim();
    return tidy(labelled || e.getAttribute('aria-label') ||
      Array.from(e.labels || []).map(l=>l.innerText).join(' ') ||
      e.getAttribute('alt') || e.innerText || e.getAttribute('placeholder') ||
      e.getAttribute('title') || ((e.type === 'submit' || e.type === 'button') ? e.value : ''));
  };
  let total = 0;
  const CONTROL_SELECTOR = 'a[href],button,input,textarea,select,summary,[role],[contenteditable=true],[tabindex]';
  function walk(root) {
    // Query actionable nodes directly rather than checking matches() for every
    // decorative DOM node. Shadow hosts still need a separate traversal.
    for (const e of root.querySelectorAll(CONTROL_SELECTOR)) {
      const shown = visible(e);
      if (!shown && !(e.tagName === 'INPUT' && e.type === 'file')) continue;
      total++;
      if (nodes.length >= limit) continue;
      nodes.push(e);
      const record = {role:role(e), name:name(e), tag:e.tagName.toLowerCase(),
        visible:shown, disabled:!!e.disabled || e.getAttribute('aria-disabled') === 'true',
        focused:e.getRootNode().activeElement === e};
      if (shown) {
        const r = e.getBoundingClientRect();
        const x = Math.max(0, r.left) + (Math.min(innerWidth, r.right) - Math.max(0, r.left)) / 2;
        const y = Math.max(0, r.top) + (Math.min(innerHeight, r.bottom) - Math.max(0, r.top)) / 2;
        const root = e.getRootNode();
        const hit = root.elementFromPoint?.(x, y);
        record.in_viewport = r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
        if (record.in_viewport && hit) record.occluded = hit !== e && !e.contains(hit);
      }
      if (e.matches('input,textarea,select')) record.value = e.type === 'password' ? '[redacted]' : tidy(e.value);
      if (e.matches('input[type=checkbox],input[type=radio]')) record.checked = e.checked;
      if (e.placeholder) record.placeholder = tidy(e.placeholder);
      if (e.href) record.href = e.href.slice(0, 500);
      if (e.tagName === 'SELECT') record.options = Array.from(e.options).slice(0,40).map(o=>({value:o.value,label:tidy(o.label),selected:o.selected}));
      records.push(record);
    }
    // Custom widgets: clickable divs/spans/labels with no semantic role. Take the
    // outermost element whose cursor is a pointer, skipping anything already
    // matched above or living inside a semantic control.
    let scanned = 0;
    for (const e of root.querySelectorAll('div,span,li,label,p,td,img,svg,section,article')) {
      if (++scanned > 4000) break;
      if (e.matches(CONTROL_SELECTOR) || e.closest(CONTROL_SELECTOR)) continue;
      if (!visible(e)) continue;
      const s = getComputedStyle(e);
      if (s.cursor !== 'pointer' && !e.hasAttribute('onclick')) continue;
      const parent = e.parentElement;
      if (parent && parent !== document.body && getComputedStyle(parent).cursor === 'pointer' && !parent.matches(CONTROL_SELECTOR)) continue;
      total++;
      if (nodes.length >= limit) continue;
      nodes.push(e);
      const r = e.getBoundingClientRect();
      const x = Math.max(0, r.left) + (Math.min(innerWidth, r.right) - Math.max(0, r.left)) / 2;
      const y = Math.max(0, r.top) + (Math.min(innerHeight, r.bottom) - Math.max(0, r.top)) / 2;
      const hit = e.getRootNode().elementFromPoint?.(x, y);
      const inView = r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
      const rec = {role:'control', name:tidy(e.innerText || e.getAttribute('alt') || e.getAttribute('title')),
        tag:e.tagName.toLowerCase(), visible:true, disabled:e.getAttribute('aria-disabled') === 'true' || s.pointerEvents === 'none',
        focused:false, clickable:true, in_viewport:inView};
      if (inView && hit) rec.occluded = hit !== e && !e.contains(hit);
      const cls = (e.getAttribute('class') || '');
      if (/\b(selected|active|checked|chosen)\b/i.test(cls) || e.getAttribute('aria-selected') === 'true') rec.selected = true;
      records.push(rec);
    }
    // Open shadow roots need a separate scan, including non-interactive hosts.
    for (const host of root.querySelectorAll('*')) {
      if (host.shadowRoot) walk(host.shadowRoot);
    }
  }
  walk(document);
  return {nodes, records, total, text:(document.body?.innerText || '').slice(0, 6000),
    ready_state:document.readyState};
}"""
