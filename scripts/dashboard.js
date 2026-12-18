'use strict';

// Only the active page has a measurable chart width.
const tabs = document.querySelectorAll('.tabbtn');
for (const button of tabs) {
  const target = 'page-' + button.dataset.tab;
  button.setAttribute('aria-controls', target);
  button.setAttribute('aria-pressed', button.classList.contains('on'));
  button.onclick = () => {
    for (const other of tabs) {
      other.classList.toggle('on', other === button);
      other.setAttribute('aria-pressed', other === button);
    }
    for (const page of document.querySelectorAll('.page')) page.hidden = page.id !== target;
  };
}

function switchButtons(group, onChange) {
  const buttons = group.querySelectorAll('.switch button');
  buttons.forEach((button, index) => {
    button.onclick = () => {
      buttons.forEach(other => other.setAttribute('aria-pressed', other === button));
      onChange(index);
    };
  });
}

function dateLabel(iso, year = false) {
  return new Date(iso + 'T00:00:00Z').toLocaleDateString('en-GB', {
    day: 'numeric', month: 'short', year: year ? 'numeric' : undefined, timeZone: 'UTC'
  });
}

// Each point contains [date, first value, second value, first label, second label].
// The same drawing and inspection behavior serves both charts.
function chart(box) {
  const plot = box.querySelector('.plot');
  const svg = plot.querySelector('svg');
  const slider = plot.querySelector('input');
  const output = box.querySelector('.readout');
  let rows = [], lines, anchor, active, limit, caption;
  function add(tag, attributes, text = '', parent = svg) {
    const element = document.createElementNS(svg.namespaceURI, tag);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
    element.textContent = text;
    parent.append(element);
    return element;
  }
  function draw() {
    const width = svg.clientWidth, height = svg.clientHeight;
    if (!rows.length || width < 100 || height < 80) return;
    svg.replaceChildren();
    const values = lines.flatMap(line => rows.map(row => row[line.col]));
    const lower = Math.min(0, limit ?? 0, ...values);
    const upper = Math.max(0, ...values);
    const span = upper - lower || .01;
    const magnitude = 10 ** Math.floor(Math.log10(span / 4));
    const step = [1, 2, 2.5, 5, 10].find(n => n * magnitude >= span / 5) * magnitude;
    const low = Math.floor(lower / step) * step;
    const high = Math.ceil(upper / step) * step || (low === 0 ? step : 0);
    const tickText = n => Number((100 * n).toPrecision(4)) + '%';
    const left = Math.max(42, 7 * Math.max(tickText(low).length, tickText(high).length) + 8);
    const right = width - 7, top = 12, bottom = height - 28;
    const x = i => rows.length === 1 ? (left + right) / 2 : left + i / (rows.length - 1) * (right - left);
    const y = n => top + (high - n) / (high - low) * (bottom - top);
    for (let i = Math.round(low / step); i <= Math.round(high / step); i++) {
      const pos = y(i * step);
      add('line', {x1:left, x2:right, y1:pos, y2:pos, stroke:i ? 'var(--line2)' : 'var(--dim)'});
      add('text', {x:left - 8, y:pos + 4, 'text-anchor':'end'}, tickText(i * step));
    }
    const intervals = Math.min(rows.length - 1, Math.max(1, Math.floor((right - left) / 96)));
    for (let i = 0; i <= intervals; i++) {
      const k = intervals ? Math.round(i * (rows.length - 1) / intervals) : 0;
      const align = !intervals ? 'middle' : i === 0 ? 'start' : i === intervals ? 'end' : 'middle';
      add('text', {x:x(k), y:height - 5, 'text-anchor':align}, dateLabel(rows[k][0]));
    }
    if (limit != null) {
      add('line', {x1:left, x2:right, y1:y(limit), y2:y(limit), stroke:'var(--bad)', 'stroke-dasharray':'5 4'});
      add('text', {x:left + 4, y:y(limit) - 6, class:'limit'}, 'Limit');
    }
    for (const line of lines) {
      const path = rows.map((row, i) => x(i) + ',' + y(row[line.col])).join(' ');
      if (lines.length === 1) {
        const gradient = add('linearGradient', {id:'tint', x1:0, x2:0, y1:0, y2:1}, '', add('defs', {}));
        [0,1].forEach(i => add('stop', {offset:i, 'stop-color':line.color,
          'stop-opacity':i === Number(limit != null) ? .22 : .015}, '', gradient));
        add('polygon', {points:left + ',' + y(0) + ' ' + path + ' ' + right + ',' + y(0), fill:'url(#tint)'});
      }
      add('polyline', {points:path, fill:'none', stroke:line.color, 'stroke-width':2,
        'stroke-linejoin':'round', 'stroke-dasharray':line.dashed ? '6 3' : 'none'});
    }
    const guide = add('line', {y1:top, y2:bottom, stroke:'var(--mut)', 'stroke-dasharray':'2 4'});
    const dots = lines.map(line => add('circle', {r:4.5, fill:line.color, stroke:'var(--panel)', 'stroke-width':1.6}));
    function show(i) {
      const row = rows[i];
      slider.value = i;
      guide.setAttribute('x1', x(i));
      guide.setAttribute('x2', x(i));
      const date = (i === anchor && caption ? caption + ' · ' : '') + dateLabel(row[0], true);
      output.replaceChildren(document.createTextNode(date));
      const labels = [date];
      lines.forEach((line, j) => {
        dots[j].setAttribute('cx', x(i));
        dots[j].setAttribute('cy', y(row[line.col]));
        const value = document.createElement('b');
        value.style.color = line.color;
        value.textContent = line.label + ' ' + row[line.col + 2];
        labels.push(value.textContent);
        output.append(value);
      });
      slider.setAttribute('aria-valuetext', labels.join(', '));
    }
    const pick = event => {
      const offset = event.clientX - svg.getBoundingClientRect().left - left;
      return Math.max(0, Math.min(rows.length - 1, Math.round(offset / (right - left) * (rows.length - 1))));
    };
    slider.oninput = () => show(active = Number(slider.value));
    slider.onpointermove = event => show(pick(event));
    slider.onclick = event => { if (event.detail) show(active = pick(event)); };
    slider.onpointerleave = () => show(active);
    show(active);
  }
  new ResizeObserver(draw).observe(svg);
  return (points, series, start, name, threshold = null) => {
    rows = points;
    lines = series;
    anchor = active = start;
    caption = name;
    limit = threshold;
    plot.hidden = output.hidden = !rows.length;
    if (!rows.length) return;
    slider.max = rows.length - 1;
    svg.setAttribute('aria-label', lines.map(line => line.label).join(' and ') +
      (limit == null ? (lines.length === 2 ? ' by shared date' : ' by scored date')
        : ' with a ' + Math.abs(limit * 100) + '% limit'));
    draw();
  };
}

const historyBox = document.querySelector('.history');
if (historyBox) {
  const points = JSON.parse(historyBox.dataset.points);
  const worst = points.reduce((a, row, i) => row[2] < points[a][2] ? i : a, 0);
  const display = chart(historyBox);
  function metric(net) {
    if (net) display(points, [{col:1, label:'Net return', color:'var(--acc)'}], points.length - 1, 'Latest');
    else display(points, [{col:2, label:'Drawdown', color:'var(--bad)'}], worst,
      points[worst][2] < 0 ? 'Worst' : '', Number(historyBox.dataset.limit));
  }
  switchButtons(historyBox, metric);
  metric(0);
}

const comparison = document.querySelector('.compare');
const pairs = JSON.parse(comparison.dataset.pairs);
const [first, second] = comparison.querySelectorAll('select');
const summary = comparison.querySelector('.summary');
const period = comparison.querySelector('.period');
const displayPair = chart(comparison);
let windowKey = 'all';
let previous = [first.value, second.value];
function compare() {
  const a = first.value, b = second.value;
  const direct = pairs[a + ':' + b];
  const rows = (direct || pairs[b + ':' + a])?.[windowKey] || [];
  const lines = [
    {col:direct ? 1 : 2, color:'var(--acc)', label:first.selectedOptions[0].text},
    {col:direct ? 2 : 1, color:'var(--other)', label:second.selectedOptions[0].text, dashed:true}
  ];
  displayPair(rows, lines, rows.length - 1, 'Latest');
  if (!rows.length) {
    period.textContent = '';
    summary.textContent = 'No shared scored days for this pair.';
    return;
  }
  const last = rows.at(-1);
  period.textContent = dateLabel(rows[0][0], true) + ' – ' + dateLabel(last[0], true) +
    ' · ' + rows.length + (rows.length === 1 ? ' shared day' : ' shared days');
  summary.replaceChildren();
  function stat(label, value, color) {
    const part = document.createElement('div');
    const number = document.createElement('strong');
    number.textContent = value;
    number.style.color = color;
    part.append(label, number);
    summary.append(part);
  }
  for (const line of lines) stat(line.label, last[line.col + 2], line.color);
  const delta = (last[lines[0].col] - last[lines[1].col]) * 100;
  const gap = delta && Math.abs(delta) < .005 ? delta.toPrecision(2) : delta.toFixed(2);
  stat('First minus second', (delta > 0 ? '+' : '') + gap + ' points', 'var(--fg)');
}
[first, second].forEach((picker, index) => {
  picker.onchange = () => {
    if (first.value === second.value) [second, first][index].value = previous[index];
    previous = [first.value, second.value];
    compare();
  };
});
switchButtons(comparison, i => { windowKey = i ? '30' : 'all'; compare(); });
compare();
