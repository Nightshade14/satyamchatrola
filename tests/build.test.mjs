import assert from 'node:assert/strict';
import { readFile, stat } from 'node:fs/promises';
import test from 'node:test';

const read = (file) => readFile(new URL(`../dist/${file}`, import.meta.url), 'utf8');
const html = await read('index.html');
const notFound = await read('404.html');
const tags = [...html.matchAll(/<[^!][^>]*>/g)].map(([tag]) => tag);
const attr = (tag, name) => tag.match(new RegExp(`\\b${name}="([^"]*)"`))?.[1];

test('the headline is readable before JavaScript runs', () => {
  assert.match(html, /<h1\b[^>]*>I make LLMs fast,<br>reliable, and measured\.<\/h1>/);
});

test('statistics show their final values in the static page', () => {
  const values = [...html.matchAll(/<div class="num">([^<]*)<\/div>/g)].map(([, value]) => value);
  assert.deepEqual(values, ['71%', '355 MB', '5M+', '+34%']);
});

test('every drawing is complete, with its first step explained, before JavaScript runs', () => {
  const figures = html.split('data-figure="').slice(1);
  assert.deepEqual(figures.map((f) => f.slice(0, f.indexOf('"'))), ['serving', 'attention', 'overload', 'scorecard']);
  for (const figure of figures) {
    const svg = figure.slice(figure.indexOf('<svg'), figure.indexOf('</svg>'));
    assert.ok(svg.split('<text').length > 8, 'drawing has no labels');
    assert.doesNotMatch(svg, /NaN|undefined/);
    assert.match(figure, /<p class="step-text[^>]*>[^<]{40,}<\/p>/);
  }
});

test('the scroll effects keep their timelines in the built CSS', async () => {
  const sheets = tags.filter((tag) => attr(tag, 'rel') === 'stylesheet').map((tag) => attr(tag, 'href').replace('/satyamchatrola/', ''));
  const css = (await Promise.all(sheets.map(read))).join('');
  for (const name of ['progress', 'settle', 'drift']) {
    assert.match(css, new RegExp(`\\{[^{}]*animation-name:${name};[^{}]*animation-timeline:(scroll|view)\\(`), `${name} has no timeline`);
  }
});

test('the canonical and social URLs use the GitHub Pages project path', () => {
  const canonical = tags.find(tag => attr(tag, 'rel') === 'canonical');
  const social = tags.find(tag => attr(tag, 'property') === 'og:url');
  assert.equal(attr(canonical ?? '', 'href'), 'https://nightshade14.github.io/satyamchatrola/');
  assert.equal(attr(social ?? '', 'content'), 'https://nightshade14.github.io/satyamchatrola/');
});

test('the social preview image is published with the site', async () => {
  const image = attr(tags.find(tag => attr(tag, 'property') === 'og:image') ?? '', 'content');
  const prefix = 'https://nightshade14.github.io/satyamchatrola/';
  assert.ok(image?.startsWith(prefix), `og:image ${image} is outside the site`);
  assert.ok((await stat(new URL(`../dist/${image.slice(prefix.length)}`, import.meta.url))).isFile(), image);
});

test('local links, scripts and styles resolve inside the published artifact', async () => {
  const ids = new Set(tags.map(tag => attr(tag, 'id')).filter(Boolean));
  const urls = new Set(tags.flatMap(tag => [attr(tag, 'href'), attr(tag, 'src')]).filter(Boolean));
  for (const url of urls) {
    if (url.startsWith('#')) {
      assert.ok(ids.has(url.slice(1)), `missing anchor ${url}`);
    } else if (url.startsWith('/')) {
      assert.ok(url.startsWith('/satyamchatrola/'), `missing project base in ${url}`);
      const relative = url.slice('/satyamchatrola/'.length) || 'index.html';
      assert.ok((await stat(new URL(`../dist/${relative}`, import.meta.url))).isFile(), url);
    }
  }
});

test('every font the stylesheet uses is preloaded so it downloads early and once', async () => {
  const sheet = attr(tags.find(tag => attr(tag, 'rel') === 'stylesheet') ?? '', 'href');
  const css = await read(sheet.slice('/satyamchatrola/'.length));
  const used = [...css.matchAll(/url\(([^)]+\.woff2)\)/g)].map(([, url]) => url.replace(/["']/g, '')).sort();
  const preloads = tags.filter(tag => attr(tag, 'rel') === 'preload' && attr(tag, 'as') === 'font');
  assert.ok(used.length > 0, 'stylesheet declares no fonts');
  assert.deepEqual(preloads.map(tag => attr(tag, 'href')).sort(), used);
  for (const tag of preloads) {
    assert.equal(attr(tag, 'type'), 'font/woff2', tag);
    assert.match(tag, /\bcrossorigin\b/, `font preload without crossorigin downloads twice: ${tag}`);
  }
});

test('pages have no placeholder text, empty links, or third party scripts and styles', () => {
  for (const page of [html, notFound]) {
    assert.ok(!page.includes('{{'), 'unfilled placeholder');
    assert.ok(!page.includes('href="#"'), 'link with no target');
    assert.doesNotMatch(page, /<script\b[^>]*\bsrc="https?:/, 'external script');
    assert.doesNotMatch(page, /<link\b[^>]*\brel="stylesheet"[^>]*\bhref="https?:/, 'external stylesheet');
  }
});

test('the 404 page links back to the portfolio', () => {
  assert.match(notFound, /<a\b[^>]*href="\/satyamchatrola\/"/);
});

test('the 404 page asks not to be indexed and claims no URL of its own', () => {
  assert.match(notFound, /<meta name="robots" content="noindex">/);
  assert.doesNotMatch(notFound, /rel="canonical"/);
  assert.doesNotMatch(notFound, /property="og:url"/);
  assert.doesNotMatch(html, /name="robots"/);
});
