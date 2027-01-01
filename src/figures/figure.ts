import HL from '../lib/hairline.js';

/** One labelled drawing with named steps. Figure.astro draws it at build time and brings it to life in the browser. */
export interface Figure {
  /** The SVG viewBox: x, y, width, height. */
  box: [number, number, number, number];
  /** What the drawing shows, for screen readers. */
  means: string;
  steps: { label: string; text: string }[];
  /** The step shown first, and the one drawn at build time. */
  start: number;
  /** Draws into the svg and returns the function that shows a step. `pick` lets the pointer choose one. */
  mount(stage: HTMLElement, svg: SVGSVGElement, pick: (step: number) => void): (step: number) => void;
}

type Anchor = 'start' | 'middle' | 'end';

/** Helpers for the flat parts of a drawing. Class names set the stroke: see "figures" in global.css. */
export const pen = (parent: Element) => ({
  box: (x: number, y: number, width: number, height: number, cls: string) =>
    HL.mk('rect', { x, y, width, height, class: cls }, parent),
  line: (d: string, cls: string) => HL.mk('path', { d, class: cls }, parent),
  ring: (cx: number, cy: number, r: number, cls: string) => HL.mk('circle', { cx, cy, r, class: cls }, parent),
  text: (words: string, x: number, y: number, anchor: Anchor = 'start', cls = '') => {
    const el = HL.mk('text', { x, y, 'text-anchor': anchor, class: cls }, parent);
    el.textContent = words;
    return el;
  },
});

/** Calls back with the mouse position in viewBox units. Touch is left out, so scrolling past does not change steps. */
export function onMouse(stage: HTMLElement, [x, y, width, height]: Figure['box'], move: (x: number, y: number) => void) {
  stage.addEventListener('pointermove', (e) => {
    if (e.pointerType !== 'mouse') return;
    const r = stage.getBoundingClientRect();
    move(x + ((e.clientX - r.left) / r.width) * width, y + ((e.clientY - r.top) / r.height) * height);
  });
}

export const show = (el: SVGElement, visible: boolean) => { el.style.visibility = visible ? '' : 'hidden'; };
export const setClass = (el: Element, cls: string) => el.setAttribute('class', cls);
