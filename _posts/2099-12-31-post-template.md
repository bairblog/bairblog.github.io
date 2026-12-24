---
layout: post
slug: post-template
permalink: /drafts/post-template/
title: "Post template and style guide"
date: 2099-12-31 09:00:00 -0800
published: false
tags: [unpublished]
visible: false
display_date: "unpublished"
draft_label: "unpublished"
# Add approval_label: "approved" only after editorial approval.
author_short: "Author One and Author Two"
author: 'Author One<sup class="author-affiliation-mark">1</sup> and Author Two<sup class="author-affiliation-mark">2</sup>'
affiliation_list:
  - id: "1"
    name: "Institution One"
  - id: "2"
    name: "Institution Two"
show_comments: false
# Add verified author profile links and affiliation_source when preparing a post.
# img: assets/your-post/card.jpg
# links:
#   - label: Paper
#     url: "https://arxiv.org/abs/YOUR_ID"
#   - label: Code
#     url: "https://github.com/OWNER/REPO"
# based_on:
#   title: "Full paper title"
#   authors: "Author One and Author Two"
#   url: "https://arxiv.org/abs/YOUR_ID"
# disclosure: "Author-provided disclosure, if applicable."
excerpt_separator: <!--more-->
---

Use this opening paragraph to introduce the problem, the authors’ contribution, and the main takeaway in their own words. Keep it understandable without the equations. The excerpt ends at the `<!--more-->` marker and appears on the preview homepage.

<!--more-->

## Using this template

Copy this file to a new `2099-12-31-unapproved-your-post.md` file. Give it a unique slug and permalink, replace the example authors and affiliations, and remove these instructions. Keep `published: false`, `display_date: "unpublished"`, and `draft_label: "unpublished"` until release is approved. Use `visible: true` to show it in the unpublished preview.

Editorial approval can be recorded with `approval_label: "approved"`. This displays **unpublished (approved)**; it does not publish the post. Leave this template itself unpublished.

## Editorial approach

Preserve the authors’ voice, claims, and scientific interpretation. Make formatting and linking consistent. Suggest substantive edits to the authors rather than silently changing their claims, results, or caveats.

Use sentence case for section headings, retaining proper names and method capitalization. Use `##` for main sections and `###` for subsections; the page already supplies the title as its single top-level heading. Prefer short paragraphs and descriptive link text over “click here.”

### Suggested structure

- Opening: problem, contribution, and takeaway.
- Background: the context readers need.
- Method: intuition first, then technical detail at the authors’ preferred depth.
- Results: the authors’ findings, figures, and comparisons.
- Discussion: implications, limitations, and next steps.
- Citation: a copyable BibTeX entry when appropriate.

This is a suggested structure, not a requirement to rewrite an author’s article.

## Authors and affiliations

Use `author_short` for the compact homepage byline and `author` for the linked article byline with affiliation markers. Match each marker to an entry in `affiliation_list`. Confirm names, profile links, institutions, and any equal-contribution marks with the authors; do not infer them.

## Paper and supporting links

Fill in `based_on` with the paper’s full title, authors, and canonical URL. Put paper, code, project, and dataset links in `links`. The shared layout creates **About this post** and **Paper and links** above the **Citation** section, or at the article’s end when no citation section exists, matching the published posts.

Link the first relevant method or paper mention naturally, using the URL from the metadata:

{% raw %}
```liquid
We introduce [**Method name**]({{ page.based_on.url }}), …
```
{% endraw %}

Use this only after setting `based_on.url`. Follow the resource labels used by comparable published posts, such as **Paper**, **Code**, **Website**, **Project page**, or **Web demo**. Avoid adding another hand-written paper/disclosure block that duplicates the shared layout. Keep any author-provided disclosure in `disclosure`.

## Figures and captions

Use the shared figure styling rather than custom fonts, caption sizes, or post-specific CSS. A standard figure looks like this:

```html
<p style="text-align:center;">
<img src="/assets/your-post/result.png"
     alt="Describe the comparison or trend shown by the figure"
     width="100%">
<br><i><b>Short caption title.</b> Explain what the reader should notice.
Include source or image-generation credit where applicable.</i>
</p>
```

Use the repository’s established asset location for the post; verify the rendered URLs in both preview and production builds. Prefer `100%` width or a deliberate smaller percentage for compact diagrams. Keep the homepage cover and article caption consistent if `cover` is supplied.

The site automatically numbers supported captions unless it detects existing figure labels or the post sets `figure_numbers: false`. Avoid adding a second set of figure numbers. Supply descriptive alt text and retain the authors’ source credits. Check that animations load and remain legible on a narrow screen.

### Static image: a scene or overview

This labeled white square stands in for your overview image. JPEG works well for photographic or richly shaded images. Replace it with your own figure and provide the correct source or generation credit in its caption.

<p style="text-align:center;">
<img src="{{ '/assets/post-template/overview.jpg' | relative_url }}" alt="White square labeled SAMPLE IMAGE, JPEG" width="100%" loading="lazy">
<br><i><b>Static overview image.</b> Replace this square with an image that introduces your topic. Explain what readers should notice and credit the source.</i>
</p>

### Static diagram: labels and structure

This labeled white square stands in for a diagram. PNG is useful for raster diagrams and screenshots; SVG is useful for vector diagrams and plots that should remain sharp when resized. Make text legible at the displayed size. This example uses 80% width to show how a smaller, centered figure looks.

<p style="text-align:center;">
<img src="{{ '/assets/post-template/diagram.png' | relative_url }}" alt="White square labeled SAMPLE DIAGRAM, PNG" width="80%" loading="lazy">
<br><i><b>Diagram with labels.</b> Replace this square with a labeled diagram. Explain the relationship or result it illustrates and credit the source.</i>
</p>

{% raw %}
```html
<p style="text-align:center;">
<img src="{{ '/assets/your-post/diagram.png' | relative_url }}"
     alt="Describe the components and the relationship being illustrated"
     width="80%" loading="lazy">
<br><i><b>Short caption title.</b> Explain the takeaway. Credit the source.</i>
</p>
```
{% endraw %}

### Animated GIF: a short process

A GIF is embedded with the same `<img>` element as a static image. Use it when motion explains a short sequence that is difficult to convey in one still. This white-square placeholder cycles through three labeled frames. GIFs have no audio or built-in playback controls; a looping GIF keeps moving while displayed. Keep the sequence short, avoid rapid flashing, and explain its takeaway in the caption so the animation is not the only explanation.

<p style="text-align:center;">
<img src="{{ '/assets/post-template/process.gif' | relative_url }}" alt="White square labeled SAMPLE GIF cycling through frames 1, 2, and 3" width="100%" loading="lazy">
<br><i><b>Animated process.</b> The frame number changes to demonstrate a looping GIF. Replace it with your process animation and describe what changes over time.</i>
</p>

{% raw %}
```html
<p style="text-align:center;">
<img src="{{ '/assets/your-post/process.gif' | relative_url }}"
     alt="Describe the change demonstrated by the animation"
     width="100%" loading="lazy">
<br><i><b>Process animation.</b> Explain the sequence and its takeaway.</i>
</p>
```
{% endraw %}

Changing `width` only changes display size, not download size. Shorten or resize the source animation when it is too large. For longer clips, or when readers need pause and playback controls, use video instead.

### Video: playback controls and a poster

This white-square sample uses a local MP4 with visible controls and no autoplay. Readers can choose when to play it and can pause or replay it. The poster is a still shown before playback; choose a representative frame for your own clip. Include captions or a transcript if speech or sound carries information.

<p style="text-align:center;">
<video controls playsinline preload="none" width="100%" poster="{{ '/assets/post-template/poster.jpg' | relative_url }}" aria-label="White-square video placeholder with three labeled steps">
<source src="{{ '/assets/post-template/demo.mp4' | relative_url }}" type="video/mp4">
<a href="{{ '/assets/post-template/demo.mp4' | relative_url }}">Download the example video</a>.
</video>
<br><i><b>Reader-controlled video.</b> Press play to see three labeled steps on a white square. Controls let readers pause and inspect a sequence instead of following a continuously looping GIF.</i>
</p>

{% raw %}
```html
<p style="text-align:center;">
<video controls playsinline preload="none" width="100%"
       poster="{{ '/assets/your-post/poster.jpg' | relative_url }}"
       aria-label="Describe the demonstration">
  <source src="{{ '/assets/your-post/demo.mp4' | relative_url }}"
          type="video/mp4">
  <a href="{{ '/assets/your-post/demo.mp4' | relative_url }}">Download video</a>.
</video>
<br><i><b>Video demonstration.</b> Explain what the clip demonstrates.</i>
</p>
```
{% endraw %}

All rendered examples above are labeled white-square placeholders stored in `assets/post-template/`. The `relative_url` filter adds the configured site prefix, including `/blog` in production. The code blocks use placeholder paths: replace them with files that actually exist. If your post uses the established Berkeley static asset host, use its full URL instead and verify the uploaded file. Keep media after the excerpt break unless you deliberately want it in the homepage tile.

## Sharing media with the editors

**Preferred author handoff: attach a Google Drive folder link to your submission or PR description instead of committing image, GIF, or video binaries directly to GitHub.** Share it with the editors so they can view and download the files. The folder is a handoff location; it is not the image host for the published article. Do not use a Drive preview/share URL as an `<img src>` or video source.

Include the following in the folder:

- Final images, GIFs, and videos, with stable filenames matching the draft: `overview.jpg`, `method.png`, `correction.gif`, and `demo.mp4`, for example.
- Editable originals or high-resolution exports in a separate `source/` folder when available.
- A short media list mapping each filename to its position in the post, caption, alt text, and source or generation credit.
- A suggested homepage image and a poster image for each video.

Copy this handoff checklist into the PR description, then replace the placeholders:

```text
Media folder: [paste the Google Drive folder URL here]
Editor access: [confirm the editors can view and download]
Post asset folder: your-post-slug/
Homepage image: overview.jpg

Filename        Placement          Caption / alt text / credit
method.png      Method section     [provide all three]
correction.gif  Correction section [provide all three]
demo.mp4        Results section    [caption, description, poster filename]
```

Keep the Drive link in the submission or PR description, not in the article body or its public resource links. Keep filenames stable during review, or tell the editors when an asset has been replaced. The template’s white-square examples are demonstration assets only; submit your actual media through the shared folder.

### How editors publish the images

The blog’s established production media location is `https://bair.berkeley.edu/static/blog/your-post-slug/`. It is separate from the article site. Each post gets its own asset folder.

1. Download the author’s final files and review their captions, filenames, size, and playback. Prepare a local asset folder for preview or a separate upload staging folder; media need not be committed to Git to be uploaded.
2. Preview the article with the prepared local files. Before release, point its production media references at the final Berkeley static URLs.
3. An editor with an EECS account in the `bair-www` group uploads the media using the repository’s `upload-assets.sh` helper. By default it stages **all files under this checkout’s `assets/` folder**, not just the current post.
4. For a single-post upload, prepare a separate folder containing only `static/blog/your-post-slug/` and pass its parent as `STAGE_ROOT`. The helper uploads those staged assets, retains unrelated remote files, and applies the documented group and permissions to the uploaded paths.
5. Verify each final media URL and the rendered article. Uploading media, pushing a Git commit, and deploying the article are separate steps. Uploading the media alone does not publish an unpublished post.

Editor-only example, after the files have been reviewed and the staging folder prepared:

```bash
# /path/to/staging/static/blog/your-post-slug/ contains the final media.
STAGE_ROOT=/path/to/staging bash upload-assets.sh YOUR_EECS_USERNAME
```

The script uploads to `/project/eecs/bair/www-bair/static/blog/` through `login.eecs.berkeley.edu`. It uses group `bair-www` and mode `775`, following the repository README. A staged file such as `static/blog/your-post-slug/method.png` is then referenced in the article as:

```html
<img src="https://bair.berkeley.edu/static/blog/your-post-slug/method.png"
     alt="Describe the method diagram" width="100%">
```

Authors can supply the Drive folder and Markdown draft without server credentials or direct uploads. Editors handle the final media URLs and deployment.

## Equations and typography

Use inline math for short expressions, such as $x \in \mathbb{R}^d$, and display math for standalone equations:

$$
\hat{y} = f_\theta(x).
$$

Use `\tag{1}` inside a display equation when numbering is needed, and refer to it consistently as Equation (1). Introduce symbols near first use. Check long equations on a narrow screen. Use the multiplication sign for prose such as **2×**, and keep units and notation consistent without changing values.

## References and notes

Use a `## References` or `## Bibliography` heading followed by the reference list. The shared script turns it into a collapsed disclosure. Markdown footnotes use a matching **Notes** disclosure with an entry count; following a footnote link opens the relevant note. Both remain readable without JavaScript and expand for printing. Keep the citation and shared site footer outside these disclosures.

## Before handing off

- Replace every example name, URL, asset path, and citation field.
- Confirm the title, byline, affiliations, links, and author-provided disclosures.
- Check heading hierarchy, figures, captions, equation rendering, and mobile readability.
- Build the staging preview with `JEKYLL_ENV=staging bundle exec jekyll build --unpublished`.
- Keep all unapproved posts excluded from production; `visible: false` alone is insufficient.
- For release, obtain approval, assign the actual publication date and permalink, rename the source file, set `published: true`, and remove all unpublished markers and preview-only labels.
- Build with `JEKYLL_ENV=production bundle exec jekyll build --config _config.yml,_config.production.yml`, and verify that remaining unpublished posts have no article pages or homepage, archive, RSS, or sitemap entries.

## Citation

Replace this example with the authors’ supplied citation. Preserve their bibliographic details.

```bibtex
@article{authorYEARkeyword,
  title   = {Full Paper Title},
  author  = {Author One and Author Two},
  year    = {YEAR},
  journal = {Venue or arXiv},
  url     = {CANONICAL_PAPER_URL}
}
```
