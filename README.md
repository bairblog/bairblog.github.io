<!-- master is the working and GitHub Pages staging branch. -->

`master` contains the staging site and is the working branch. Push site updates
with `git push origin master`. The `test` branch is available for experiments;
the workflow builds both branches but deploys only `master`. Production releases
continue to use the separate `production` branch.


# BAIR Blog Instructions

This is the repository for the BAIR blog, located at `bair.berkeley.edu/blog/`.
Posts are located in `_posts`. Preview locally, and then push to the master
branch, which will generate a preview at `bairblog.github.io`. This is the link
we give to authors to preview their posts. If you have any questions, please
contact the current BAIR blog editors.

Contents:

- [Quick Pipeline](#quick-pipeline)
- [Writing Posts](#writing-posts)
    - [Images](#images)
    - [YouTube Videos](#youtube-videos)
    - [Previewing Locally](#previewing-locally)
- [How to Update](#how-to-update)
    - [Steps](#steps)
    - [Push to the Server](#push-to-the-server)
    - [Setting Permissions](#setting-permissions)
- [References](#references)


## Rebuilding a production release

Use the `production` checkout with the Ruby version in `.ruby-version`.
Run `bundle install` once on a new checkout, then run `make pbuild` to build
the full site in `_site/` without contacting the EECS server. The build uses
the committed `Gemfile.lock`, both Jekyll config files and the commit time
for feeds, cache keys and publication eligibility. Commit changes before
building a release. A later publication date needs a new release commit.

To reproduce a release, check out its commit and run the same commands.
Generated files stay out of Git. Images served by the BAIR static server
are managed separately. For a current-time production preview use
`make build-prod`.

To publish, the editor runs `bash server_push.sh EECS_USERNAME` from the
production checkout. It runs `make pbuild`, copies all of `_site/*` to the
blog directory and applies the documented permissions to uploaded paths
owned by that account. See [Push to the Server](#push-to-the-server).

### Unapproved candidate files and staging order

Unapproved candidates remain in `_posts/` as Markdown files, with the common
placeholder prefix `2099-12-31-unapproved-`, for example
`_posts/2099-12-31-unapproved-supermimic.md`. This is a valid but deliberately
far-future filename date, not a publication commitment. Invalid prefixes like
`12-99-99` would not work in `_posts/`. The visible marker is exactly `unpublished` in bright red, shown once per candidate
on the homepage, article, and archive.

Staging uses `--unpublished`; every candidate remains `published: false` so
production excludes it. Explicit valid `date` fields control staging order
instead of the filename prefix. Explicit `slug` and `permalink` fields keep
existing preview URLs and discussion keys unchanged:

| Internal date (sorting only) | Candidate |
| --- | --- |
| 2026-12-06 | Agentic Data Curation |
| 2026-12-14 | SuperMimic |
| 2026-12-21 | Hardening Neural Networks for Space |
| 2026-12-23 | Agent Plasticity |
| 2026-12-28 | Learning Continually from Inference Compute |

At approval, rename the file with its real date prefix, update `date`, remove
`draft_label` and `display_date`, and set `published: true`. Review `permalink`
if the public URL should change with the publication date.

## Global typography

Edit `_data/typography.yml` to change the site's font families in one place:
`body` controls article text and homepage excerpts; `headings`, `captions`,
`ui` (bylines and controls), `navigation`, `footer`, and `code` control the
other shared styles. Each value is a CSS font stack. To use a new web font,
add its CSS URL to `stylesheets` in that same file, including the needed
weights and italics. System fonts such as Georgia need no stylesheet.
Jekyll rebuilds these settings automatically during local preview; refresh
the browser to see the change. Article-specific font flags are not needed.

# Quick Pipeline

A quick TL;DR for the entire pipeline:

- Download all the images and GIFs that the author gave and copy over to the
  blog's `static` folder on the server, *and adjust permissions* (don't
  forget!).
- Pick one representative image for the blog post and add that to the GitHub (so
  it's in the `assets` folder).
- Copy and paste stuff from the Google Doc to a new post in the `_posts` folder.
  When writing, refer to figures on the blog server.
- **Copy the three lines of code that have the Twitter card**, taking care to
  ensure that the title and images change based on each post.
- Send the draft to the authors, get feedback, revise, etc.
- Publish live to the server by pushing to the `production` branch.  Adjust
  permissions of all new folders created.
- Send MailChimp campaign, being sure to adjust the links to the new blog post
  in the three designated areas.

See the following sections for details.


# Writing Posts

There are a few important things to know about our specific blog format. This
section is intended as a guide for members of the blog editorial board when they
have to convert posts in Google Doc form (from the student/postdoc/faculty
authors) to Markdown.

## Paper, Code and Data Links

Keep links to the paper, code, data and project page out of the teaser (the
text above `<!--more-->`, which the home page shows) and out of the byline.
List them in the post's front matter instead:

```yaml
links:
  - label: Paper
    url: "https://arxiv.org/abs/XXXX.XXXXX"
  - label: Code
    url: "https://github.com/..."
```

The post layout prints them as a "Paper and links" section in the same place
under every article: directly above the post's `## Citation` heading, or at the
end of the article if the post has none. End the post with `## Citation` and
the BibTeX entry in a fenced block marked `bibtex`, so that the entry wraps on
phones instead of scrolling sideways.

## Images

To avoid putting all images and gifs into this GitHub repository, and to avoid
having to copy the entire `_site` folder to where the blog lives, we save the
images inside the folder `/project/eecs/bair/www-bair/static/blog`. 
(Notice that the old location was /eecs/interact but now it should be /eecs/bair.) 
To upload images to the server, see instructions [here](#push-to-the-server) and [here](#setting-permissions).
Each blog post gets its own folder of images/gifs, even if it has only one.

To upload the current checkout's assets, run `bash upload-assets.sh YOUR_EECS_USERNAME`.
The script stages a fresh copy, uploads it to `/project/eecs/bair/www-bair/static/blog/`,
and applies group `bair-www` and mode `775` only to the uploaded paths that need changes.
It retains unrelated server files. Your EECS account must belong to `bair-www`.

Make sure you avoid using the `site.url` and `site.baseurl` liquid tags. That
is, earlier we used the following code:

```
<p style="text-align:center;">
<img src="{{site.url}}{{site.baseurl}}/assets/mh_test/different_tests.png" alt="different_tests" width="600"><br>
<i>
Functions $f$ and $g$ can serve as acceptance tests for Metropolis-Hastings.
Given current sample $\theta$ and proposed sample $\theta'$, the vertical axis
represents the probability of accepting $\theta'$.
</i>
</p>
```

But **do not use that**. Instead, use an explicit link to the static folder
(and please use `https` instead of `http`):

```
<p style="text-align:center;">
<img src="https://bair.berkeley.edu/static/blog/mh_test/different_tests.png" alt="different_tests" width="600"><br>
<i>
Functions $f$ and $g$ can serve as acceptance tests for Metropolis-Hastings.
Given current sample $\theta$ and proposed sample $\theta'$, the vertical axis
represents the probability of accepting $\theta'$.
</i>
</p>
```

The above also represents how we prefer to use captions for figures, and how to
center images, control width, etc. Note, however, that using hyperlinks in
Jekyll format (using `[text](link)`) for the captions doesn't work, so use the
explicit HTML code.

Set `width=""` for images that should span the full column width.

Remove the italics if there is no figure caption.


## YouTube Videos

To insert YouTube videos, use

```
{% include youtubePlayer.html id="yourVideoID" %}
```

For example, if the video is `https://www.youtube.com/watch?v=XPFQ9TBvtCE`,
then the ID would be `XPFQ9TBvtCE`.

## Previewing Locally

To preview locally, run `bundle exec jekyll serve` as described in [the Jekyll
starter guide][2]. If all goes well, and you [have jekyll installed][7], you
should see the following output:

```
danielseita$ bundle exec jekyll serve
Configuration file: /Users/danielseita/bairblog/_config.yml
Configuration file: /Users/danielseita/bairblog/_config.yml
            Source: /Users/danielseita/bairblog
       Destination: /Users/danielseita/bairblog/_site
 Incremental build: disabled. Enable with --incremental
     Generating...
                    done in 0.434 seconds.
 Auto-regeneration: enabled for '/Users/danielseita/bairblog'
Configuration file: /Users/danielseita/bairblog/_config.yml
    Server address: http://127.0.0.1:4000/blog/
  Server running... press ctrl-c to stop.
```

Note that this may not work for outdated Jekyll versions. I'm using version
3.4.4. here. Also, this would correspond to the production branch, not the
master (and for converting posts, you should generally be working with the
master branch).

Once you did that, copy the URL `http://127.0.0.1:4000/blog/` to your web
browser and you should see your post there. Double check that all links are
working and that all images are showing up. Oh, and if you modify your post and
save it, Jekyll automatically refreshes the website, so just refresh it in your
browser.



# How to Update

This section of the README explains the process of how to update the official
BAIR Blog at `bair.berkeley.edu/blog`. At this point, the person pushing it
should have gotten confirmation from the student authors that the preview on
`bairblog.github.io` looks good.

## Steps

- We have two branches, master and production. Use master for
  `bairblog.github.io` which is GitHub's built-in feature for updating websites,
  and for giving previews to authors.  The production branch is used for copying
  the files over to the place where the blog lives.

- When you're ready to deploy, do `git checkout production` and then `git merge
  master` to get the production branch updated. However ...

- Production uses the explicit `_config.production.yml` override. Keep staging
  defaults in `_config.yml`; do not edit them when merging. The staging config uses:

  ```
  baseurl:     ""
  url:         "https://bairblog.github.io/"
  ```

  The production override uses:

  ```
  baseurl:     "/blog"
  url:         "https://bair.berkeley.edu"
  ```

- Comments: every post ends with a Discussion block
  (`_includes/discussion.html`). Readers reply on X and Bluesky. Public Bluesky
  posts that link to the article are listed in the reader's browser; nothing is
  set up per post. Settings are in `_data/discussion_settings.yml`.

  - To attach the announcement post to an article, add the post's slug (its
    file name in `_posts/` without the date and `.md`) to
    `_data/discussion.yml`, with `x: post:` and/or `bluesky: post:` set to the
    address of the announcement. The file starts with a commented example.
  - To hide a reply, add its address to `hidden:` under the same slug. A
    Bluesky profile address hides everything by that account.
  - Disqus is no longer used. `show_comments` in a post's front matter has no
    effect.

- Keep unreleased posts `published: false`. They can safely remain on the
  production branch: the production visibility guard removes them from builds.
  `visible: false` only controls listings and is not a publication safeguard.

- Once things have been [deployed to the server](#push-to-the-server), you're
  not done! You have to change permissions of any file you may have created. For
  this, check:

  - Any new directories created. Every new month, for instance, starts a new
    directory, and then the day within that month, etc., and all these need to
    have their permissions set to be more generic.
  - Any images in the `assets` and/or `static/blog` folders that you added.

  See the [corresponding subsection on setting permissions](#setting-permissions).

- For the next post, switch back to `master` and merge production. Keep the
  staging defaults and use the production override for server builds.

**TODO add instructions on how to manage potential merging issues?**


## Push to the Server

For previewing locally, you should use:

```
bundle exec jekyll serve
```

However, if you want to get this actually deployed online, you need to run it in
**production mode**:

```
JEKYLL_ENV=production bundle exec jekyll serve --config _config.yml,_config.production.yml
```

This should *still* generate an appropriate blog for you to preview *locally* at
`http://127.0.0.1:4000/blog/`. However, the difference with this command is that
it will *automatically* configure the `_site` folder to have the correct links
in it (bair.berkeley.edu and whatever your baseurl was). If you didn't add the
production environment, the `_site` folder would contain a bunch of
`http://localhost:4000` links.

Then, copy over the files to the server:
(Notice that the old location was /eecs/interact but now it should be /eecs/bair)

```
scp -r _site/* seita@login.eecs.berkeley.edu:/project/eecs/bair/www-bair/blog/
```

so that the contents of `_site` go in `blog`.  **There should be no permission
denied errors here (including files not relevant to the current update). If
there are, then we made a mistake with permissions somewhere**.


## Setting Permissions

When you copy files over to where the blog lives, you must ensure that the
permissions are set appropriately so that other members of the blog editorial
board can edit the files, and that viewers can see it.

This requires changing the **group** to be `bair-www` and the permissions set to
775. Here's an example, assuming that I've created a folder called `confluence`
to put the corresponding blog post images/gifs here. After copying to the
folder, the permissions are correctly adjusted:

```
[seita@login:/project/eecs/bair/www-bair/static/blog]$ chgrp -R bair-www confluence
[seita@login:/project/eecs/bair/www-bair/static/blog]$ chmod -R 775 confluence
[seita@login:/project/eecs/bair/www-bair/static/blog]$ ls -lh confluence/
total 15736
-rwxrwxr-x   1 seita    bair-www    5.9M Dec 31 16:02 cityscapes_sample_results.gif
-rwxrwxr-x   1 seita    bair-www     94K Dec 31 16:02 csVis.png
-rwxrwxr-x   1 seita    bair-www     98K Dec 31 16:02 dpe8C7u.png
-rwxrwxr-x   1 seita    bair-www    316K Dec 31 16:02 NQaMdTl.png
-rwxrwxr-x   1 seita    bair-www    173K Dec 31 16:02 pascalVis.png
-rwxrwxr-x   1 seita    bair-www     65K Dec 31 16:02 pipeline.jpg
-rwxrwxr-x   1 seita    bair-www    126K Dec 31 16:02 sample_result.png
```

The parent directory (`confluence`) should also have permissions set at `drwxrwxr-x`.

(By the way, you obviously need to be a member of the `bair-www` group to do
this ... so we need to contact the IT staff behind the server.)

Don't forget to also change permissions of the folders that start with
`year/month/day/title/...`.


# References

Important references for understanding Jekyll, particularly with regards to
links:

- [Jekyll's instructions][1], including [installation here][8].
- [Understanding baseurl][4]
- [Configuring for project GitHub pages][3] (this is a "project" page because we're
  putting it on bair.berkeley.edu/blog and not in a personal github website).
- [Changing the root URL to be the correct one][5]
- [Jekyll docs on configurations][6]

Installation note: if you're getting an error about not finding the gem
bundler, you may be able to fix it by [installing the correct bundler
version][9].


[1]:https://jekyllrb.com/docs/posts/
[2]:http://jekyllrb.com/docs/quickstart/
[2]:https://jekyllrb.com/docs/configuration/#specifying-a-jekyll-environment-at-build-time
[3]:http://downtothewire.io/2015/08/15/configuring-jekyll-for-user-and-project-github-pages/
[4]:https://byparker.com/blog/2014/clearing-up-confusion-around-baseurl/
[5]:https://github.com/jekyll/jekyll/issues/5853
[6]:https://jekyllrb.com/docs/configuration/#specifying-a-jekyll-environment-at-build-time
[7]:https://jekyllrb.com/docs/installation/
[8]:https://jekyllrb.com/docs/installation/
[9]:https://bundler.io/blog/2019/01/04/an-update-on-the-bundler-2-release.html

### Author affiliations and contribution notes

Use the shared FrontierCS-style credit block when the source supplies affiliations.
Keep author profile links in `author`; append a numbered marker to each author
whose affiliation is known, for example:

```yaml
author: '<a href="https://example.com/">Author Name</a><sup class="author-affiliation-mark">1</sup>'
author_short: '<a href="https://example.com/">Author Name</a>'
affiliation_list:
  - id: "1"
    name: UC Berkeley
  - id: "2"
    name: Princeton University
author_notes:
  - symbol: "*"
    text: Equal contribution
  - symbol: "†"
    text: Correspondence
```

Use the same IDs beside names and in `affiliation_list`; multiple affiliations
can use a marker such as `1,2`. Keep contribution symbols beside the applicable
authors and include only the corresponding notes. `author_short` keeps markers
off homepage cards. An institution shared by all authors can omit its `id` and
use no author markers. Both lists are optional: omit unknown affiliations and
unconfirmed contribution roles rather than inferring them. Existing HTML in
`affiliations` remains supported for older posts. Paper-author credits can use
the same markers in `paper_authors`.

### Production visibility guard

Unpublished source posts can remain on any branch. `_plugins/production_visibility.rb`
removes them before pagination, feeds, sitemaps, and article pages are generated
when `JEKYLL_ENV=production` or the production config's
`deployment_environment: production` is set. Any of these marks a post unpublished:

- `published: false` (the canonical release flag)
- `tags: [unpublished]`
- `draft_label: unpublished`

The production guard overrides accidental `--unpublished`, `--drafts`, and
`--future` flags. Staging uses `JEKYLL_ENV=staging` with `--unpublished`.
For release, clear all unpublished markers and set the approved date. Build
production with `make build-prod`. The Gemfile explicitly loads the guard even
when the GitHub Pages gem enables safe mode; retain that require and use
`bundle exec` for builds.
This controls generated output, not source visibility or separately uploaded assets.

Verify the guard with `bundle exec ruby tools/check_production_visibility.rb`.
