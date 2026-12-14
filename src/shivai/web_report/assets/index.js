/* SHiVAi interactive report: index of subjects (data embedded in index.html as window.SHIVA_INDEX). */
(function () {
  'use strict';
  const D = window.SHIVA_INDEX;
  const $ = (id) => document.getElementById(id);
  const markers = Object.keys(D.markers);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  let sortKey = 'subject_id';

  // Edits made on the subject pages (removed and split clusters), remembered by this browser
  function review(s) {
    const key = `shiva_web_report:${D.results || ''}:${s.subject_id}`;
    let removed = 0;
    let split = 0;
    try {
      Object.values(JSON.parse(localStorage.getItem(`${key}:removed`) || '{}')).forEach((l) => { removed += l.length; });
      Object.values(JSON.parse(localStorage.getItem(`${key}:splits`) || '{}')).forEach((l) => { split += l.length; });
    } catch (err) { /* storage unavailable */ }
    return { removed, split, n: removed + split };
  }
  let sortDir = 1;

  $('meta').textContent = `${D.subjects.length} subject${D.subjects.length === 1 ? '' : 's'} · generated ${D.generated.replace('T', ' ')} · from ${D.results}`;

  const cols = [{ key: 'subject_id', label: 'Subject' }, { key: 'images', label: 'Images' }];
  markers.forEach((m) => {
    cols.push({ key: `${m}.n_clusters`, label: 'n', num: true, marker: m });
    cols.push({ key: `${m}.total_mm3`, label: 'mm³', num: true, marker: m });
  });
  cols.push({ key: 'failed_qc', label: 'QC' }, { key: 'review', label: 'Review' }, { key: 'pdf', label: 'PDF' });

  const groupRow = '<tr><th colspan="2"></th>'
    + markers.map((m) => `<th class="group" colspan="2" style="--gc:${D.markers[m].color}" title="${esc(D.markers[m].long)}">${esc(D.markers[m].name)}</th>`).join('')
    + '<th colspan="3"></th></tr>';
  $('subject-head').innerHTML = groupRow + '<tr>' + cols.map((c) => `<th data-key="${c.key}"${c.num ? ' class="num"' : ''}>${c.label}</th>`).join('') + '</tr>';

  function value(s, key) {
    if (key.includes('.')) {
      const [m, k] = key.split('.');
      return s.markers[m] ? s.markers[m][k] : -1;
    }
    if (key === 'images') return s.images.join(' ');
    if (key === 'failed_qc') return s.qc_checked === false ? -1 : s.failed_qc.length;
    if (key === 'pdf') return s.pdf_report ? 1 : 0;
    if (key === 'review') return review(s).n;
    return s[key];
  }

  const NO_QC = 'Not checked: no preprocessing QC file (results_summary/preproc_qc/failed_qc.json) in the results folder';
  if (D.subjects.length && D.subjects.every((s) => s.qc_checked === false)) {
    $('only-qc').closest('label').hidden = true;  // nothing to filter on
  }

  function render() {
    const q = $('search').value.trim().toLowerCase();
    const onlyQc = $('only-qc').checked;
    const rows = D.subjects.filter((s) => (!q || s.subject_id.toLowerCase().includes(q)) && (!onlyQc || s.failed_qc.length));
    rows.sort((a, b) => {
      const x = value(a, sortKey); const y = value(b, sortKey);
      return typeof x === 'string' ? sortDir * x.localeCompare(y, undefined, { numeric: true }) : sortDir * (x - y);
    });
    $('count').textContent = `${rows.length} shown`;
    $('subject-rows').innerHTML = rows.map((s) => {
      const cells = [`<td><a href="${esc(s.href)}">${esc(s.subject_id)}</a></td>`,
        `<td>${s.images.map((k) => k.toUpperCase()).join(', ')}</td>`];
      markers.forEach((m) => {
        const r = s.markers[m];
        cells.push(r ? `<td class="num">${r.n_clusters}</td><td class="num">${r.total_mm3.toFixed(1)}</td>` : '<td class="num muted">–</td><td class="num muted">–</td>');
      });
      cells.push(s.failed_qc.length ? `<td><span class="badge warn" title="${esc(s.failed_qc.join(', '))}">Failed</span></td>`
        : (s.qc_checked === false ? `<td class="muted" title="${NO_QC}">–</td>` : '<td class="muted" title="Not flagged by the preprocessing QC">OK</td>'));
      const r = review(s);
      cells.push(r.n ? `<td title="Edits saved in this browser; save the cleaned maps from the subject page">${[r.removed ? `${r.removed} removed` : '', r.split ? `${r.split} split` : ''].filter(Boolean).join(', ')}</td>` : '<td class="muted">–</td>');
      cells.push(s.pdf_report ? `<td><a href="${esc(s.pdf_report)}" target="_blank" rel="noopener">PDF</a></td>` : '<td class="muted">–</td>');
      return `<tr>${cells.join('')}</tr>`;
    }).join('');
    document.querySelectorAll('#subject-head th[data-key]').forEach((th) => {
      th.setAttribute('aria-sort', th.dataset.key === sortKey ? (sortDir > 0 ? 'ascending' : 'descending') : 'none');
    });
  }

  document.querySelectorAll('#subject-head th[data-key]').forEach((th) => th.addEventListener('click', () => {
    const k = th.dataset.key;
    if (k === sortKey) sortDir *= -1; else { sortKey = k; sortDir = th.classList.contains('num') ? -1 : 1; }
    render();
  }));
  $('search').addEventListener('input', render);
  $('only-qc').addEventListener('change', render);
  render();
})();
