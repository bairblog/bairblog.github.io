# Rosetta components

Interactive figures for the post. One component per file; the loader
(`index.js`) is included on every post page by `ssg/post.py::_rosetta_head`
and mounts every placeholder it finds. Mounting is lazy: a figure's module,
CSS, d3 and data load only when it comes within 1200px of the viewport
(`data-height` reserves its space until then). Under automation it mounts
everything at once, so screenshots are deterministic; `?lazy` forces lazy
mounting there and `?eager` turns it off anywhere. `data-rv-ready` on `<html>`
and the `rv:ready` event still mean "every figure on the page has mounted".

## Markdown placeholder

Start every line at column 0, because pandoc turns indented lines into code blocks.

```html
<div class="rv-figure l-body-outset" data-component="scaling-law" data-height="360">
<div class="rv-fallback">
Text description for no-JS readers and screen readers. Markdown and $math$ work.
</div>
<div class="rv-caption">
**Figure 2.** Caption, markdown and $math$ allowed.
</div>
</div>
```

## Component module: `components/<name>.js`

```js
export const css = true;                 // optional: also load ./<name>.css first
export default async function mount(stage, ctx) {
  const [d3, data] = await Promise.all([ctx.d3(), ctx.data("scaling_language.json")]);
  function render(reason) { /* full redraw at ctx.width(), reading ctx.tokens(...) */ }
  render();
  return { render };                     // loader re-calls on theme flip and width change
}
```

`ctx` provides: `el`, `stage`, `opts` (`data-*`), `data(file)`, `json(path)`, `text(file)`,
`asset(path)`, `d3()`, `width()`, `dark`, `reducedMotion`, `static`, `token(prop, fb)`,
`tokens(spec)`, `onTheme`, `onResize`, `onMotionPref`, `onVisible`, `animate`, `uid`, `tex`.

The full guide is in the authoring notes kept with the blog's working notes, AUTHORING.md.
