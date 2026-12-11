# Repository Guidelines

## Project Structure & Module Organization

This repository serves Jiwon Kang's academic site directly from the root through GitHub Pages. `index.html` is the homepage and `cv.html` is the web CV. Edit site styles in `css/index.css`, behavior in `js/index.js`, and media in `images/`; the other CSS and JS files are vendored libraries. `CV_LATEX/CV.tex` produces the linked `CV_LATEX/CV.pdf`. `CV_LATEX/local/applications/` holds CVs tailored to specific postings (for example, `Adobe_R172064/`); `CV_LATEX/local/phd/` holds a separate PhD variant. These local copies are Git-ignored: edit the relevant variant without replacing the linked CV. `blog-backup/` is an archived Jekyll blog, not part of the live site. Root files such as `.nojekyll`, `robots.txt`, `sitemap.xml`, and search-engine verification HTML support deployment and indexing.

## Build, Test, and Development Commands

- `python3 -m http.server 8000` (from the root): preview at `http://localhost:8000`.
- `cd CV_LATEX && latexmk -pdf CV.tex`: rebuild the linked CV PDF after LaTeX changes.

The live HTML, CSS, and JS have no build step; GitHub Pages serves them as committed. The npm and Bundler files under `blog-backup/` apply only to that archive.

## Coding Style & Naming Conventions

Follow the surrounding style: two-space indentation in HTML and CSS blocks, four spaces in `js/index.js`, and descriptive, lowercase hyphenated CSS classes. Reuse the existing publication classes (`publication-card`, `venue-badge`, `author-me`) and design tokens in `css/index.css`; consult `STYLESEED.md` for the visual system. Keep site asset links root-absolute (for example, `/images/portrait.jpg`). Do not edit minified vendor files for site changes. There is no configured formatter or linter.

## Testing Guidelines

There is no automated test suite or coverage target for the live site. Preview both pages after edits, check desktop and mobile layouts, and exercise affected interactions such as the news toggle and publication lightbox. Check image and PDF links in the local preview. After CV changes, rebuild the PDF and visually inspect its pages. Keep publication and education details consistent across `index.html`, `cv.html`, and `CV_LATEX/CV.tex` where they appear.

## Commit & Pull Request Guidelines

Recent commits use short, action-oriented subjects (for example, `Update academic status and RAIN-GS venue year`), though some older subjects are generic. Prefer a specific imperative subject. In pull requests, describe the content changed, note any CV/PDF synchronization, and include screenshots for visible layout changes. Record what changed, where, and why at the top of `CONTEXT.md`; read any folder-level `CONTEXT.md` before working in that folder.
