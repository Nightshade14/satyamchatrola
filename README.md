# Satyam Chatrola — portfolio

Personal portfolio for **Satyam Chatrola**, AI Systems Engineer specializing in LLM inference, reliability, and evals.

Live: **https://nightshade14.github.io/satyamchatrola/**

## Stack and rendering

- Astro static HTML on GitHub Pages: one scrolling page in a light "blue engraving" style, plus a branded `404.html`.
- Self hosted Latin variable fonts: Geist and Geist Mono, preloaded from the page head so they download with the HTML. Icons are Phosphor SVGs inlined at build time by `src/components/Icon.astro`. Nothing loads from a CDN.
- All illustrations are inline SVG engravings. The small ones are in `src/components/art/`, where `Defs.astro` defines the hatch patterns and the star symbol once.
- The hero and the three specialty drawings explain a system step by step. Their code is in `src/figures/`, and `src/components/art/Figure.astro` shows them. The build draws the first step into the HTML with the same code that the browser runs (`still.ts`), so the two cannot differ. The script then adds the step buttons and the motion.
- `src/lib/hairline.js` is the engine of [@lucasmarkes/hairline](https://github.com/lucasmarkes/hairline) 0.5.1 (MIT), copied because the npm package exports only finished figures. Do not edit it; `hairline.d.ts` types the parts in use.
- All text, statistics, and links are in the static HTML. Scripts only add smooth mouse wheel scrolling, scroll reveals, the mobile menu, the current section in the nav, the tagline word reveal, the hero ticker tape, and the steps and motion in the drawings.
- [Lenis](https://github.com/darkroomengineering/lenis) smooths the mouse wheel (`src/lib/smooth-scroll.ts`). The page moves as far as it would without it. Touchpads and phones keep the browser's own scrolling, and phones do not download it.
- The progress line, the hero drawing's drift, and the project cards' growth are CSS scroll animations in `global.css`. Write them with separate `animation-*` properties: the build merges the `animation` shorthand with `animation-timeline` into a form that browsers reject.
- The drawings with CSS motion (care-companion and the footer) carry `data-motion`. Their looping motion runs only while on screen; one-shot motion plays the first time a drawing shows. Each drawing is complete and still until the script runs.
- Reduced motion turns off reveals, the tagline animation, the ticker tape, and the drawing motion. The ticker tape also pauses off screen and in hidden tabs.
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

Before publishing UI changes, check narrow phones (320px and 390px), tablet and desktop widths, keyboard focus, the mobile menu, and section links. Confirm that the page stays readable with scripts off and with reduced motion. [The production readiness audit](docs/production-readiness.md) describes the earlier 3D design and is kept for history.

## Editing content

Copy and data live at the top of `src/pages/index.astro`: the `proof`, `stats`, `pillars`, `skills`, `highlights`, `featured`, `projects`, `articles`, and `socials` arrays. The latency claim is **71%**.

Design tokens (colors, spacing, easing) and named text styles are in `src/styles/global.css`; font declarations are in `src/styles/fonts.css`. PDFs live under `public/pdf/`. `public/images/satyam-avatar.jpg` is the 112px portrait shown beside the name in the hero.

`public/images/satyam-social-card.jpg` is the link preview image (`og:image`). It is a 1200 × 627 card with the hero headline, the three focus areas, and an earlier engraved GPU drawing, with no photo. Update it when the headline changes.

## Deployment

CI is kept minimal: pull requests run no workflow. Pushing to `main` runs `.github/workflows/deploy.yml`, which installs from the lockfile, builds, and publishes the static artifact. The type check, tests, and dependency audit run only in the local pre-commit hook, so a commit made with `--no-verify` or from a clone without the hook reaches deploy unchecked. Build and deployment jobs each have a ten-minute timeout.

In **Settings → Pages**, set **Source** to **GitHub Actions**. The current project site uses `site: 'https://nightshade14.github.io'` and `base: '/satyamchatrola'` in `astro.config.mjs`.

A root user site requires a repository named **`Nightshade14.github.io`**, with `base: '/'`. If changing the domain or base, update the expected published URL in `tests/build.test.mjs` and verify generated links, social metadata, and `sitemap.xml` before deployment. This distinction follows the [Astro GitHub Pages guide](https://docs.astro.build/en/guides/deploy/github/).
