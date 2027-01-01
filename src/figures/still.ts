import type { Figure } from './figure';

/** The few DOM features the drawings use, so they can run once at build time. */
class Node {
  attrs = new Map<string, string>();
  style: Record<string, string | number> = {};
  children: Node[] = [];
  textContent = '';
  constructor(readonly tag: string) {}
  setAttribute(name: string, value: unknown) { this.attrs.set(name, String(value)); }
  appendChild(child: Node) { this.children.push(child); return child; }
  addEventListener() {}
  classList = {
    toggle: (name: string, on: boolean) => {
      const names = new Set((this.attrs.get('class') ?? '').split(' ').filter(Boolean));
      if (on) names.add(name); else names.delete(name);
      this.attrs.set('class', [...names].join(' '));
    },
  };
  inner(): string { return this.textContent + this.children.map(String).join(''); }
  toString() {
    const css = Object.entries(this.style).filter(([, v]) => v !== '')
      .map(([k, v]) => `${k.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}:${v}`).join(';');
    const attrs = [...this.attrs, ...(css ? [['style', css]] : [])].filter(([, v]) => v !== '').map(([k, v]) => ` ${k}="${v}"`).join('');
    return `<${this.tag}${attrs}>${this.inner()}</${this.tag}>`;
  }
}

/** The figure's first step as SVG markup, in the pose reduced motion uses. The browser globals exist only during the call. */
export function still(figure: Figure): string {
  const browser: Record<string, unknown> = {
    document: { createElementNS: (_: string, tag: string) => new Node(tag) },
    IntersectionObserver: class { observe() {} },
    matchMedia: () => ({ matches: true, addEventListener() {} }),
    requestAnimationFrame: () => 1,
  };
  const scope = globalThis as Record<string, unknown>;
  const before = Object.keys(browser).map((name) => [name, scope[name]] as const);
  Object.assign(scope, browser);
  try {
    const svg = new Node('svg');
    figure.mount(new Node('div') as unknown as HTMLElement, svg as unknown as SVGSVGElement, () => {})(figure.start);
    return svg.inner();
  } finally {
    for (const [name, value] of before) if (value === undefined) delete scope[name]; else scope[name] = value;
  }
}
