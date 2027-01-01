import { onMouse, pen, setClass, show, type Figure } from './figure';

// One attention head. Columns are keys, rows are queries. Prefill computes the prompt's rows in one pass;
// each decode step computes one row. Words stand in for tokens, and the weights are illustrative.
const WORDS = ['The', 'cat', 'sat', 'on', 'the', 'mat', '.'];
const PROMPT = 4;
const WEIGHTS = [
  [1],
  [0.35, 0.65],
  [0.1, 0.6, 0.3],
  [0.1, 0.2, 0.5, 0.2],
  [0.1, 0.15, 0.2, 0.4, 0.15],
  [0.05, 0.3, 0.25, 0.1, 0.2, 0.1],
  [0.05, 0.1, 0.15, 0.1, 0.1, 0.35, 0.15],
];
const X = 60, Y = 66, W = 25, H = 18; // the grid's corner and its cell size
const RIGHT = X + 7 * W, BOTTOM = Y + 7 * H;
const middle = (column: number) => X + column * W + W / 2;
const shade = (weight: number) => `url(#${weight >= 0.35 ? 'h45d' : weight >= 0.2 ? 'h45' : 'dots'})`;

export const attention: Figure = {
  box: [0, 0, 320, 228],
  means: 'Attention with a KV cache: prefill computes all prompt rows at once, then each decode step computes one row and reuses the saved keys and values.',
  start: 1,
  steps: [
    { label: 'Prefill', text: 'All 4 prompt tokens run in one pass. Their keys (K) and values (V) are saved in the cache. The first new token comes out.' },
    { label: 'Decode 1', text: 'Only “the” is computed. It compares itself with 4 saved keys and its own, mixes the values, and “mat” comes out.' },
    { label: 'Decode 2', text: 'Only “mat” is computed. The 5 earlier pairs are reused, 1 new pair is saved, and “.” comes out.' },
    { label: 'Decode 3', text: 'Only “.” is computed. The 6 earlier pairs are reused, 1 new pair is saved, and the answer ends.' },
  ],
  mount(stage, svg, pick) {
    const { box, line, text } = pen(svg);
    text('tokens', 4, 13);
    text('KV cache', 4, 38);
    text('queries', 12, Y + 63, 'middle').setAttribute('transform', `rotate(-90 12 ${Y + 63})`);
    text('one attention', 319, 30, 'end', 'dim');
    text('head', 319, 43, 'end', 'dim');

    // One column per token: its word, its saved key and value, and an arrow into the grid.
    const columns = WORDS.map((word, c) => ({
      word: text(word, middle(c), 13, 'middle'),
      pair: ['K', 'V'].map((name, i) => ({
        slot: box(X + c * W + 2, 20 + i * 15, W - 4, 13, 'm'),
        name: text(name, middle(c), 30 + i * 15, 'middle'),
      })),
      arrow: line(`M${middle(c)} 51V60m-2.5 -2.5l2.5 3.5l2.5 -3.5`, 'm'),
    }));
    const cells = WORDS.map((_, r) => WORDS.map((_, c) => box(X + c * W, Y + r * H, W, H, 'l')));
    text('masked', middle(5), Y + 15, 'middle', 'dim');
    text('(future)', middle(5), Y + 28, 'middle', 'dim');
    box(X, Y, 7 * W, 7 * H, 's');
    const rows = WORDS.map((word, r) => text(word, X - 5, Y + r * H + 13, 'end'));
    const computed = box(X, Y, 0, 0, 'b');

    // The token each computed row gives; it is the next row's query.
    text('next token', 319, Y + (PROMPT - 1) * H - 5, 'end');
    const outputs = [...WORDS.slice(PROMPT), 'end'].map((word, i) => {
      const y = Y + (PROMPT - 1 + i) * H + H / 2;
      return {
        arrow: line(`M${RIGHT + 4} ${y}h14m-4 -3.5l4.5 3.5l-4.5 3.5`, 'm'),
        slot: box(RIGHT + 24, y - 8, 36, 16, 'm'),
        word: text(word, RIGHT + 42, y + 3.5, 'middle'),
      };
    });
    const brackets = line('', 'm');
    const reused = text('reused', 0, BOTTOM + 22, 'middle');
    const fresh = text('', 0, BOTTOM + 22, 'middle', 'on');
    const bracket = (from: number, to: number) => `M${X + from * W + 2} ${BOTTOM + 4}v4H${X + to * W - 2}v-4`;

    onMouse(stage, attention.box, (_, y) => {
      if (y > Y && y < BOTTOM) pick(Math.max(0, Math.floor((y - Y) / H) - PROMPT + 1));
    });

    return (step) => {
      const last = PROMPT - 1 + step; // the newest row
      const first = step === 0 ? 0 : last; // the oldest row computed in this pass
      const tone = (i: number, done: string) => (i > last ? 'off' : i >= first ? 'on' : done);
      columns.forEach(({ word, pair, arrow }, c) => {
        const isNew = c >= first && c <= last;
        setClass(word, tone(c, ''));
        show(arrow, c <= last);
        for (const { slot, name } of pair) {
          setClass(slot, c > last ? 'l dash' : isNew ? 'h' : 'm');
          slot.style.fill = isNew ? 'url(#h45)' : '';
          show(name, c <= last);
        }
      });
      rows.forEach((row, r) => setClass(row, tone(r, 'dim')));
      cells.forEach((row, r) => row.forEach((cell, c) => {
        cell.style.fill = c <= r && r <= last ? shade(WEIGHTS[r][c]) : '';
        cell.style.fillOpacity = r >= first ? '' : '0.28';
      }));
      computed.setAttribute('y', String(Y + first * H));
      computed.setAttribute('width', String((last + 1) * W));
      computed.setAttribute('height', String((last - first + 1) * H));
      outputs.forEach(({ arrow, slot, word }, i) => {
        setClass(slot, i === step ? 'h' : 'm');
        for (const el of [arrow, slot, word]) {
          show(el, i <= step);
          el.style.opacity = i === step ? '' : '0.4';
        }
      });
      brackets.setAttribute('d', step === 0 ? bracket(0, PROMPT) : bracket(0, last) + bracket(last, last + 1));
      show(reused, step > 0);
      reused.setAttribute('x', String(X + (last * W) / 2));
      fresh.textContent = step === 0 ? 'all new, one pass' : 'new';
      fresh.setAttribute('x', String(step === 0 ? X + (PROMPT * W) / 2 : middle(last)));
    };
  },
};
