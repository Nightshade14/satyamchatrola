# Satyam Chatrola — portfolio

Personal portfolio for **Satyam Chatrola**, AI Systems Engineer specializing in LLM inference, reliability, and evals.

Live: **https://nightshade14.github.io/satyamchatrola/**

## Stack and rendering

- Astro static HTML on GitHub Pages: one scrolling page in a light "blue engraving" style, plus a branded `404.html`.
- Self hosted Latin variable fonts: Libre Bodoni for display, Rethink Sans for text, and Geist Mono inside the drawings, preloaded from the page head so they download with the HTML. Icons are Phosphor SVGs inlined at build time by `src/components/Icon.astro`. Nothing loads from a CDN.
- All illustrations are inline SVG engravings. The small ones are in `src/components/art/`, where `Defs.astro` defines the star symbol and the hatch patterns once, in blue for cream sheets and in light blue for ink sheets.
- The hero is a 3D graphics card, drawn with [Three.js](https://threejs.org) in the same engraved line style (`src/world/`). One fixed canvas sits behind the page, and scrolling flies the camera along the tokens, over the chip, and between its cores. The card comes back, closed, behind the footer. `card.ts` builds the parts, `engrave.ts` has the line and outline shaders, and `index.ts` has the camera views and the labels. `index.ts` measures the room the words leave free and fits the card into it, so do not place the hero or footer card by hand. The scene loads after the page, adds about 147 KB compressed, draws only while the hero or the footer is on screen, and lowers its resolution when frames are slow.
- An inline script in `Base.astro` adds two classes before the first paint. `html.fx` means the visitor has not asked for reduced motion. `html.gl` means the browser also has WebGL 2 and is not saving data. Without `gl`, the hero is the flat line drawing described next. Without `fx`, the scroll scenes are off too.
- The other scroll scenes are in `src/lib/motion.ts` and `src/styles/motion.css`: one screen for each result, skill sheets that sink back, headings that rise word by word, and the care-companion drawing that opens to full width. The blue areas for 395 ms to 13 ms and 14 GB to 355 MB are drawn to scale, and each of the 5,000 dots is 1,000 products. Keep them true when a number changes.
- The flat hero drawing and the three specialty drawings explain a system step by step. Their code is in `src/figures/`. `Machine.astro` shows the flat hero card, which stays on screen while the page scrolls through its steps; `Figure.astro` shows the others with step buttons. The build draws the first step into the HTML with the same code that the browser runs (`still.ts`), so the two cannot differ. The script then adds the steps and the motion.
- The opening plays in the hero itself, once per browser tab: an inline script in `Base.astro` adds `html.intro` before the first paint, and `Machine.astro` measures the load time and runs the sequence (2.25 seconds). Any key, click, touch, or scroll ends it. It does not play with reduced motion, without scripts, for links to a section, or when the page took more than a second to get ready.
- `src/lib/hairline.js` is the engine of [@lucasmarkes/hairline](https://github.com/lucasmarkes/hairline) 0.5.1 (MIT), copied because the npm package exports only finished figures. Do not edit it; `hairline.d.ts` types the parts in use.
- All text, statistics, and links are in the static HTML. Scripts only add smooth mouse wheel scrolling, the opening, the 3D card, the scroll scenes, the mobile menu, the nav's current section and color, the tagline word reveal, the request chart's readout, and the steps and motion in the drawings.
- [Lenis](https://github.com/darkroomengineering/lenis) smooths the mouse wheel (`src/lib/smooth-scroll.ts`). The page moves as far as it would without it. Touchpads and phones keep the browser's own scrolling, and phones do not download it.
- The large figures filling with ink, the growing bars, the request chart, and the closing headline are CSS scroll animations in `studio.css`. With `fx`, the scroll scenes replace them in the results and the closing headline, so there they run only without scripts. Write them with separate `animation-*` properties: the build merges the `animation` shorthand with `animation-timeline` into a form that browsers reject.
- The drawings with CSS motion (care-companion and the footer) carry `data-motion`. Their looping motion runs only while on screen; one-shot motion plays the first time a drawing shows. Each drawing is complete and still until the script runs.
- Reduced motion turns off the opening, the 3D card, the scroll scenes, the scroll animations, the tagline animation, and the drawing motion.
- Canonical and social URLs and the sitemap include the GitHub Pages project path.

## Develop and verify

Use **Node.js 24.22.1 or newer within 24.x** (the first 24.x release with the October 2026 security fixes) and the committed lockfile. `.npmrc` sets `engine-strict=true`, so `npm ci` refuses an older Node.js, and CI installs the latest 24.x on every run:

```bash
npm ci
npm run dev      # http://localhost:4321/satyamchatrola/
npm run typecheck  # astro check: type errors in .astro and .ts files
npm run check      # build static output, then run regression tests
npm run preview    # inspect dist/ in a browser
npm audit --audit-level=high
```

`.githooks/pre-commit` runs the type check, the build and tests, and the audit before every commit, and cancels the commit if one fails. Enable it once per clone with `git config core.hooksPath .githooks`. The audit needs internet; skip the hook once with `git commit --no-verify`. TypeScript stays on 6 because `@astrojs/check` does not support TypeScript 7 yet. `package.json` overrides `css-what` to `^8.1.0`, the first release with the fixes for three moderate advisories. Astro's `svgo` still asks for 7.x. The override only changes the module format, from CommonJS and ESM to ESM only, so the `svgo` selector plugins keep working. Remove it once `svgo` depends on `css-what` 8.1 or later. `package.json` also overrides `domutils` to `^4.2.0`, because versions up to 4.0.2 have high severity advisories and `css-select` 6 still asks for 3.x. Remove that one once `svgo` uses `css-select` 7 or later.

`npm run build` generates `dist/`. `npm test` alone expects an existing production build.

Tests run the queue and circuit breaker simulation behind the reliability drawing, check how wheel events are told apart, and check the generated HTML: the headline, statistics, and drawings without JavaScript, canonical URLs, local links and anchors, no placeholder text or empty links, no third party scripts or stylesheets, and the 404 page.

Before publishing UI changes, check narrow phones (320px and 390px), a phone held sideways, upright and sideways tablets, desktop and very wide screens, keyboard focus, the mobile menu, and section links. Confirm that the page stays readable with scripts off, with reduced motion, and without WebGL. [The production readiness audit](docs/production-readiness.md) describes an earlier 3D design and is kept for history.

## Editing content

Copy and data live at the top of `src/pages/index.astro`: the `proof`, `pillars`, `skills`, `jobs`, `featured`, `projects`, `articles`, and `socials` arrays. The résumé in `public/pdf/` is the source of truth for every claim: p99 latency went from **395 ms to 13 ms**, and the 71% is mean loop lag.

Design tokens (colors, spacing, easing), the reset, and the drawing styles are in `src/styles/global.css`; the page's own styles are in `src/styles/studio.css`; font declarations are in `src/styles/fonts.css`. PDFs live under `public/pdf/`.

`public/images/satyam-link-preview.jpg` is the link preview image (`og:image`). It is a 2400 × 1254 card, twice the minimum size LinkedIn accepts so it stays sharp, on ink blue with the hero headline, the name and role, and the hero's graphics card, with thicker lines and no photo or small labels. Update it when the headline changes.

## Deployment

CI is kept minimal: pull requests run no workflow. Pushing to `main` runs `.github/workflows/deploy.yml`, which installs from the lockfile, builds, and publishes the static artifact. The type check, tests, and dependency audit run only in the local pre-commit hook, so a commit made with `--no-verify` or from a clone without the hook reaches deploy unchecked. Build and deployment jobs each have a ten-minute timeout.

In **Settings → Pages**, set **Source** to **GitHub Actions**. The current project site uses `site: 'https://nightshade14.github.io'` and `base: '/satyamchatrola'` in `astro.config.mjs`.

A root user site requires a repository named **`Nightshade14.github.io`**, with `base: '/'`. If changing the domain or base, update the expected published URL in `tests/build.test.mjs` and verify generated links, social metadata, and `sitemap.xml` before deployment. This distinction follows the [Astro GitHub Pages guide](https://docs.astro.build/en/guides/deploy/github/).
