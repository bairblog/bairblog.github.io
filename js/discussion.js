/*
 * Comments section in the footer under every post (see _includes/discussion.html,
 * _data/discussion.yml and _data/discussion_settings.yml).
 *
 * Bluesky: when the block nears the viewport, asks Bluesky (no login, no key) which
 * public posts link to the article, shows them, and writes the counts into the row.
 * The replies to a post are fetched when the reader opens that post's replies.
 * Hacker News: at the same moment, asks the public Hacker News search (no login, no
 * key) for stories that link to the article and writes the totals into its group.
 * Share row: the same two lookups write a live count beside the Bluesky and Hacker
 * News icons in "Spread the word" (_includes/share_buttons.html).
 * X: the official embeds are created when the reader opens the X group. Nothing is
 * requested from X before that.
 * LinkedIn: the post named in the data file is framed when the reader opens its group.
 *
 * Everything fetched is third-party text. It is only ever written with
 * createElement + textContent, never as HTML, and every link is rebuilt from
 * validated identifiers rather than taken from the response. A failed request
 * leaves the share icons and shows nothing.
 */
(function () {
  'use strict';

  var THREAD_API = 'https://public.api.bsky.app/xrpc/app.bsky.feed.getPostThread';
  // The documented public host refuses searchPosts without a login; this one answers.
  // It may stop: a search that fails is treated as "nothing to show".
  var SEARCH_API = 'https://api.bsky.app/xrpc/app.bsky.feed.searchPosts';
  var SEARCH_PAGE = 'https://bsky.app/search?q=';
  var WIDGETS_SRC = 'https://platform.twitter.com/widgets.js';
  var HN_API = 'https://hn.algolia.com/api/v1/search';
  var HN_ITEM = 'https://news.ycombinator.com/item?id=';
  var HN_SEARCH_PAGE = 'https://hn.algolia.com/?q=';
  var LINKEDIN_EMBED = 'https://www.linkedin.com/embed/feed/update/';
  var THREAD_TYPE = 'app.bsky.feed.defs#threadViewPost';
  var SEARCH_LIMIT = 30;      // hits asked for per search
  var MAX_POSTS = 20;         // Bluesky posts listed per article
  var MAX_LISTED = 5;         // posts taken from the data file
  var MAX_REPLIES = 50;       // reply cards shown per thread
  var MAX_NESTED = 5;         // nested replies shown under one reply
  var MAX_TEXT = 600;         // characters of post text shown
  var MAX_NAME = 64;          // characters of a display name shown
  var HN_LIMIT = 30;          // Hacker News stories asked for
  var MAX_STORIES = 5;        // Hacker News stories listed per article
  var MAX_TITLE = 160;        // characters of a story title shown
  var TIMEOUT_MS = 10000;

  // Self-applied labels that keep a post (or everything by an account) off the page.
  // Labels applied by a moderation service, and any label starting with "!", always do.
  var BLOCKED_LABELS = [
    'porn', 'sexual', 'nudity', 'sexual-figurative', 'graphic-media', 'gore', 'nsfl',
    'corpse', 'self-harm', 'spam', 'scam', 'impersonation', 'misleading', 'rude',
    'threat', 'intolerant', 'extremist', 'illicit', 'security', 'unsafe-link',
    'engagement-farming', 'inauthentic', 'sensitive', 'needs-review'
  ];

  var HANDLE_RE = /^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+$/i;
  var DID_RE = /^did:[a-z]+:[A-Za-z0-9._:%-]{1,256}$/;
  var RKEY_RE = /^[A-Za-z0-9._:~-]{1,512}$/;
  var TWEET_ID_RE = /^[0-9]{1,25}$/;
  var HN_ID_RE = /^[0-9]{1,12}$/;
  var LINKEDIN_URN_RE = /^urn:li:(share|activity|ugcPost):[0-9]{1,25}$/;

  // ---------- small helpers ----------

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }

  function externalLink(href, text, className) {
    var a = el('a', className, text);
    a.href = href;
    a.target = '_blank';
    a.rel = 'noopener';
    return a;
  }

  // Text with its web addresses made into links. Only http(s) addresses that parse
  // become links; everything else stays text.
  function linkedText(tag, className, text) {
    var node = el(tag, className);
    var parts = String(text).split(/(https?:\/\/[^\s<>"']+)/);
    parts.forEach(function (part, index) {
      if (!part) { return; }
      if (index % 2 === 1) {
        var tail = (/[.,;:!?)\]]+$/.exec(part) || [''])[0];
        var address = part.slice(0, part.length - tail.length);
        var url = null;
        try { url = new URL(address); } catch (error) { url = null; }
        if (url && (url.protocol === 'http:' || url.protocol === 'https:')) {
          node.appendChild(externalLink(url.href, address));
          if (tail) { node.appendChild(document.createTextNode(tail)); }
          return;
        }
      }
      node.appendChild(document.createTextNode(part));
    });
    return node;
  }

  function clip(value, max) {
    var chars = Array.from(String(value === undefined || value === null ? '' : value));
    if (chars.length <= max) { return { text: chars.join(''), clipped: false }; }
    return { text: chars.slice(0, max).join('').replace(/\s+$/, '') + '…', clipped: true };
  }

  function pathPart(value) {
    // ":" is legal in a path segment and bsky.app expects DIDs unescaped.
    return encodeURIComponent(value).replace(/%3A/gi, ':');
  }

  function isActor(value) {
    return typeof value === 'string' && (DID_RE.test(value) || HANDLE_RE.test(value));
  }

  // "https://bsky.app/profile/<actor>/post/<rkey>" or "at://<actor>/app.bsky.feed.post/<rkey>"
  function parsePostRef(value) {
    var text = String(value || '').trim();
    var match = /^https:\/\/bsky\.app\/profile\/([^\/?#]+)\/post\/([^\/?#]+)\/?(?:[?#].*)?$/.exec(text) ||
                /^at:\/\/([^\/?#]+)\/app\.bsky\.feed\.post\/([^\/?#]+)$/.exec(text);
    if (!match) { return null; }
    var actor;
    try { actor = decodeURIComponent(match[1]); } catch (e) { return null; }
    if (!isActor(actor) || !RKEY_RE.test(match[2])) { return null; }
    return { actor: actor, rkey: match[2] };
  }

  function postUrl(actor, rkey) {
    return 'https://bsky.app/profile/' + pathPart(actor) + '/post/' + pathPart(rkey);
  }

  function refKey(actor, rkey) {
    return actor.toLowerCase() + '/' + rkey;
  }

  function actorKey(actor) {
    return 'actor:' + actor.toLowerCase();
  }

  function storyKey(id) {
    return 'hn:' + id;
  }

  function hasBlockedLabel(labels, ownerDid) {
    if (!Array.isArray(labels)) { return false; }
    return labels.some(function (label) {
      if (!label || label.neg) { return false; }
      var val = String(label.val || '').toLowerCase();
      if (!val) { return false; }
      if (val.charAt(0) === '!') { return true; }              // !hide, !warn, !no-unauthenticated ...
      if (label.src !== ownerDid) { return true; }             // applied by a moderation service
      return BLOCKED_LABELS.indexOf(val) !== -1;               // self-applied content warning
    });
  }

  function safeAvatar(value) {
    if (typeof value !== 'string' || value.length > 600) { return null; }
    var url;
    try { url = new URL(value); } catch (e) { return null; }
    if (url.protocol !== 'https:' || url.username || url.password) { return null; }
    return url;
  }

  function postTime(post) {
    var created = Date.parse(post.record && post.record.createdAt);
    var indexed = Date.parse(post.indexedAt);
    // createdAt is set by the author's client; never trust one later than the index time.
    if (isNaN(created) || (!isNaN(indexed) && created > indexed)) { created = indexed; }
    return isNaN(created) ? null : new Date(created);
  }

  function formatDate(date) {
    try {
      return date.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
    } catch (e) {
      return date.toISOString().slice(0, 10);
    }
  }

  function plural(count, one, many) {
    return count + ' ' + (count === 1 ? one : many);
  }

  function count(value) {
    return typeof value === 'number' && value > 0 ? Math.floor(value) : 0;
  }

  // Runs `callback` once, the first time the <details> is open.
  function onFirstOpen(details, callback) {
    var done = false;
    function run() {
      if (details.open && !done) { done = true; callback(); }
    }
    details.addEventListener('toggle', run);
    run();
  }

  function fetchJson(url) {
    var controller = typeof AbortController === 'function' ? new AbortController() : null;
    var timer = setTimeout(function () { if (controller) { controller.abort(); } }, TIMEOUT_MS);
    return fetch(url, {
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      signal: controller ? controller.signal : undefined
    }).then(function (response) {
      if (!response.ok) { throw new Error('HTTP ' + response.status); }
      return response.json();
    }).then(function (data) {
      clearTimeout(timer);
      return data;
    }, function (error) {
      clearTimeout(timer);
      throw error;
    });
  }

  function fetchThread(ref, depth) {
    var uri = 'at://' + ref.actor + '/app.bsky.feed.post/' + ref.rkey;
    return fetchJson(THREAD_API + '?uri=' + encodeURIComponent(uri) + '&depth=' + depth + '&parentHeight=0');
  }

  // Entries of the `hidden` list: Bluesky post URLs or at:// URIs, Bluesky profile URLs
  // (everything by that account), X status URLs or IDs, Hacker News item URLs.
  function readHiddenList(section) {
    var hidden = Object.create(null);
    String(section.getAttribute('data-bd-hidden') || '').split(/\s+/).forEach(function (entry) {
      if (!entry) { return; }
      hidden[entry] = true;
      var ref = parsePostRef(entry);
      if (ref) { hidden[refKey(ref.actor, ref.rkey)] = true; }
      var profile = /^https:\/\/bsky\.app\/profile\/([^\/?#]+)\/?$/.exec(entry);
      if (profile && isActor(profile[1])) { hidden[actorKey(profile[1])] = true; }
      var status = /\/status\/([0-9]+)/.exec(entry);
      if (status) { hidden[status[1]] = true; }
      var story = /^https:\/\/news\.ycombinator\.com\/item\?id=([0-9]+)$/.exec(entry);
      if (story) { hidden[storyKey(story[1])] = true; }
    });
    return hidden;
  }

  // ---------- Bluesky: reading ----------

  // Turns one post of a response into a plain, validated object, or null to skip it.
  function readPost(post, hidden) {
    if (!post || typeof post.uri !== 'string' || !post.author || !post.record) { return null; }
    var ref = parsePostRef(post.uri);
    var author = post.author;
    if (!ref || !DID_RE.test(ref.actor) || author.did !== ref.actor) { return null; }
    if (hasBlockedLabel(post.labels, author.did) || hasBlockedLabel(author.labels, author.did)) { return null; }
    var handle = HANDLE_RE.test(author.handle) && author.handle !== 'handle.invalid' ? author.handle : '';
    if (hidden[post.uri] || hidden[refKey(ref.actor, ref.rkey)] || hidden[actorKey(ref.actor)] ||
        (handle && (hidden[refKey(handle, ref.rkey)] || hidden[actorKey(handle)]))) {
      return null;
    }
    var parent = post.record.reply;
    return {
      uri: post.uri,
      did: ref.actor,
      rkey: ref.rkey,
      handle: handle,
      name: clip(author.displayName || handle || 'Bluesky user', MAX_NAME).text,
      avatar: safeAvatar(author.avatar),
      url: postUrl(ref.actor, ref.rkey),
      date: postTime(post),
      text: typeof post.record.text === 'string' ? post.record.text.trim() : '',
      hasEmbed: !!post.embed,
      likes: count(post.likeCount),
      reposts: count(post.repostCount),
      quotes: count(post.quoteCount),
      replies: count(post.replyCount),
      rootUri: parent && parent.root && typeof parent.root.uri === 'string' ? parent.root.uri : '',
      children: []
    };
  }

  function byDate(a, b) {
    return (a.date ? a.date.getTime() : 0) - (b.date ? b.date.getTime() : 0);
  }

  // The replies under one node of a thread, oldest first; blocked and missing posts are skipped.
  function readReplies(nodes, hidden) {
    return nodes.map(function (node) {
      if (!node || node.$type !== THREAD_TYPE) { return null; }
      var reply = readPost(node.post, hidden);
      if (reply && Array.isArray(node.replies)) { reply.children = node.replies; }
      return reply;
    }).filter(Boolean).sort(byDate);
  }

  // ---------- Bluesky: drawing ----------

  function avatarNode(post) {
    var holder = el('span', 'bair-discussion__avatar');
    holder.setAttribute('aria-hidden', 'true');
    var initial = Array.from(post.name.replace(/^[^A-Za-z0-9À-￿]+/, ''))[0] || '?';
    holder.appendChild(el('span', 'bair-discussion__initial', initial.toUpperCase()));
    if (post.avatar) {
      var img = document.createElement('img');
      img.alt = '';
      img.loading = 'lazy';
      img.decoding = 'async';
      img.referrerPolicy = 'no-referrer';
      img.width = 32;
      img.height = 32;
      img.addEventListener('error', function () { if (img.parentNode) { img.parentNode.removeChild(img); } });
      // Bluesky's CDN serves a small variant of every avatar; use it when the URL has the known shape.
      var url = post.avatar;
      if (url.hostname === 'cdn.bsky.app' && url.pathname.indexOf('/img/avatar/plain/') === 0) {
        url = new URL(url.href);
        url.pathname = url.pathname.replace('/img/avatar/plain/', '/img/avatar_thumbnail/plain/');
      }
      img.src = url.href;
      holder.appendChild(img);
    }
    return holder;
  }

  // `showReplies` adds the reply count, for cards whose replies are not drawn on the page.
  function postCard(post, showReplies) {
    var card = el('article', 'bair-discussion__post');
    card.appendChild(avatarNode(post));

    var body = el('div', 'bair-discussion__body');
    var meta = el('p', 'bair-discussion__meta');
    // The author goes to their profile, the date to the post itself.
    var profile = post.url.split('/post/')[0];
    meta.appendChild(externalLink(profile, post.name, 'bair-discussion__name'));
    if (post.handle) {
      meta.appendChild(document.createTextNode(' '));
      meta.appendChild(externalLink(profile, '@' + post.handle, 'bair-discussion__handle'));
    }
    if (post.date) {
      meta.appendChild(document.createTextNode(' '));
      var time = el('time', '', formatDate(post.date));
      time.dateTime = post.date.toISOString();
      var when = externalLink(post.url, '', 'bair-discussion__date');
      when.appendChild(time);
      meta.appendChild(when);
    }
    body.appendChild(meta);

    var clipped = clip(post.text, MAX_TEXT);
    if (clipped.text) { body.appendChild(linkedText('p', 'bair-discussion__text', clipped.text)); }

    var foot = el('p', 'bair-discussion__foot');
    if (post.likes) { foot.appendChild(el('span', '', plural(post.likes, 'like', 'likes'))); }
    if (post.reposts) { foot.appendChild(el('span', '', plural(post.reposts, 'repost', 'reposts'))); }
    if (post.quotes) { foot.appendChild(el('span', '', plural(post.quotes, 'quote', 'quotes'))); }
    if (showReplies && post.replies) { foot.appendChild(el('span', '', plural(post.replies, 'reply', 'replies'))); }
    var linkText = clipped.clipped ? 'Read in full on Bluesky'
      : (post.hasEmbed ? 'View with attachment on Bluesky' : 'View on Bluesky');
    foot.appendChild(externalLink(post.url, linkText));
    body.appendChild(foot);

    card.appendChild(body);
    return card;
  }

  function moreLink(href, text) {
    var p = el('p', 'bair-discussion__more');
    p.appendChild(externalLink(href, text));
    return p;
  }

  // Draws the replies of one fetched thread into `holder`.
  function renderReplies(holder, data, siteHidden, rootUrl) {
    var root = data && data.thread;
    if (!root || root.$type !== THREAD_TYPE || !root.post) { throw new Error('thread unavailable'); }

    // Replies the thread's author hid on Bluesky are still returned by the API.
    var hidden = Object.create(siteHidden);
    [data.threadgate, root.post.threadgate].forEach(function (gate) {
      var list = gate && gate.record && gate.record.hiddenReplies;
      if (Array.isArray(list)) { list.forEach(function (uri) { hidden[String(uri)] = true; }); }
    });

    var replies = readReplies(Array.isArray(root.replies) ? root.replies : [], hidden);
    if (!replies.length) {
      var none = el('p', 'bair-discussion__note', 'No replies can be shown here. ');
      none.appendChild(externalLink(rootUrl, 'View the thread on Bluesky'));
      holder.appendChild(none);
      return;
    }

    var left = MAX_REPLIES;
    var cut = false;
    var list = el('ol', 'bair-discussion__list bair-discussion__list--replies');
    replies.forEach(function (reply) {
      if (left <= 0) { cut = true; return; }
      var item = el('li', 'bair-discussion__item');
      item.appendChild(postCard(reply, false));
      left -= 1;

      var nestedList = el('ol', 'bair-discussion__list bair-discussion__list--nested');
      var deeper = false;
      readReplies(reply.children, hidden).forEach(function (child, index) {
        if (index >= MAX_NESTED || left <= 0) { deeper = true; return; }
        var childItem = el('li', 'bair-discussion__item');
        childItem.appendChild(postCard(child, true));
        nestedList.appendChild(childItem);
        left -= 1;
        if (child.replies > 0) { deeper = true; }
      });
      if (nestedList.childNodes.length) { item.appendChild(nestedList); }
      if (deeper) {
        var more = moreLink(reply.url, 'More replies on Bluesky');
        more.className += ' bair-discussion__more--nested';
        item.appendChild(more);
      }
      list.appendChild(item);
    });
    holder.appendChild(list);
    if (cut) {
      holder.appendChild(moreLink(rootUrl, 'Showing the first ' + MAX_REPLIES + ' replies. View the full thread on Bluesky'));
    }
  }

  // A closed "Show N replies" control; the thread is fetched when the reader opens it.
  function repliesControl(post, hidden) {
    var details = el('details', 'bair-discussion__replies');
    var closedText = 'Show ' + plural(post.replies, 'reply', 'replies');
    var summary = el('summary', 'bair-discussion__replies-summary', closedText);
    var panel = el('div', 'bair-discussion__replies-panel');
    details.appendChild(summary);
    details.appendChild(panel);
    details.addEventListener('toggle', function () {
      summary.textContent = details.open ? 'Hide replies' : closedText;
    });
    onFirstOpen(details, function () {
      var note = el('p', 'bair-discussion__note', 'Loading replies…');
      note.setAttribute('role', 'status');
      panel.appendChild(note);
      fetchThread({ actor: post.did, rkey: post.rkey }, 2).then(function (data) {
        // Built off-page and attached in one step, so a malformed response leaves nothing half-drawn.
        var holder = el('div', 'bair-discussion__thread');
        renderReplies(holder, data, hidden, post.url);
        panel.removeChild(note);
        panel.appendChild(holder);
      }).catch(function () {
        note.textContent = 'Replies could not be loaded. ';
        note.appendChild(externalLink(post.url, 'View the thread on Bluesky'));
      });
    });
    return details;
  }

  function renderPosts(panel, posts, hidden, moreHref) {
    var list = el('ol', 'bair-discussion__list');
    posts.forEach(function (post) {
      var item = el('li', 'bair-discussion__item');
      item.appendChild(postCard(post, false));
      if (post.replies > 0) { item.appendChild(repliesControl(post, hidden)); }
      list.appendChild(item);
    });
    panel.appendChild(list);
    if (moreHref) { panel.appendChild(moreLink(moreHref, 'More posts on Bluesky')); }
  }

  // ---------- Bluesky: finding the posts ----------

  // The search's `url` filter ignores a trailing slash and a query string but not the
  // scheme: posts that link to the http address and posts that link to the https one are
  // two different sets (measured on 2026-12-02), so both are asked for.
  function searchForms(publicUrl) {
    var match = /^https?:\/\/([^\s\/?#]+\.[^\s\/?#]+\/[^\s]*)$/i.exec(publicUrl);
    return match ? ['https://' + match[1], 'http://' + match[1]] : [];
  }

  function initBluesky(section, hidden, report) {
    var group = section.querySelector('[data-bd-group="bluesky"]');
    if (!group || typeof fetch !== 'function') { return; }
    var counter = group.querySelector('[data-bd-count]');
    var panel = group.querySelector('[data-bd-panel]');
    var listed = String(section.getAttribute('data-bd-listed') || '').split(/\s+/)
      .map(parsePostRef).filter(Boolean).slice(0, MAX_LISTED);
    var forms = section.getAttribute('data-bd-search') === 'true'
      ? searchForms(String(section.getAttribute('data-bd-url') || '')) : [];
    if (!counter || !panel || (!listed.length && !forms.length)) { return; }

    var more = false;      // more posts exist than are listed here
    var hits = [];

    Promise.all(forms.map(function (form) {
      return fetchJson(SEARCH_API + '?q=*&url=' + encodeURIComponent(form) + '&limit=' + SEARCH_LIMIT)
        .catch(function () { return null; });
    })).then(function (answers) {
      var seen = Object.create(null);
      var byRef = Object.create(null);
      answers.forEach(function (answer) {
        if (!answer || !Array.isArray(answer.posts)) { return; }
        if (answer.cursor) { more = true; }
        answer.posts.forEach(function (raw) {
          var post = readPost(raw, hidden);
          if (!post || seen[post.uri]) { return; }
          seen[post.uri] = true;
          hits.push(post);
          byRef[refKey(post.did, post.rkey)] = post;
          if (post.handle) { byRef[refKey(post.handle, post.rkey)] = post; }
        });
      });
      // A listed post the search did not return is looked up on its own.
      return Promise.all(listed.map(function (ref) {
        var found = byRef[refKey(ref.actor, ref.rkey)];
        if (found) { return found; }
        return fetchThread(ref, 0).then(function (data) {
          var root = data && data.thread;
          return root && root.$type === THREAD_TYPE ? readPost(root.post, hidden) : null;
        }).catch(function () { return null; });
      }));
    }).then(function (first) {
      var posts = [];
      var used = Object.create(null);
      var known = Object.create(null);
      first.concat(hits).forEach(function (post) { if (post) { known[post.uri] = true; } });
      first.forEach(function (post) {
        if (post && !used[post.uri]) { used[post.uri] = true; posts.push(post); }
      });
      hits.sort(function (a, b) { return byDate(b, a); });     // newest first
      hits.forEach(function (post) {
        if (used[post.uri]) { return; }
        // A reply inside a thread that is listed is read there, under "Show replies".
        if (post.rootUri && post.rootUri !== post.uri && known[post.rootUri]) { return; }
        used[post.uri] = true;
        posts.push(post);
      });
      if (posts.length > MAX_POSTS) { posts = posts.slice(0, MAX_POSTS); more = true; }

      if (!posts.length) { return; }
      // With more posts than are listed, every total is a lower bound.
      function total(key, one, many) {
        var sum = key ? posts.reduce(function (all, post) { return all + post[key]; }, 0) : posts.length;
        if (!sum) { return ''; }
        return more ? sum + '+ ' + many : plural(sum, one, many);
      }
      var found = total('', 'post', 'posts');
      var likes = total('likes', 'like', 'likes');
      var reposts = total('reposts', 'repost', 'reposts');
      counter.textContent = [found, total('replies', 'reply', 'replies'), likes, reposts].filter(Boolean).join(', ');
      group.hidden = false;
      report('bluesky', found,
        [found, likes, reposts, total('quotes', 'quote', 'quotes')].filter(Boolean).join(', ') + ' on Bluesky');
      onFirstOpen(group, function () {
        renderPosts(panel, posts, hidden, more && forms.length ? SEARCH_PAGE + encodeURIComponent(forms[0]) : '');
      });
    }).catch(function () { /* a lookup that fails shows nothing */ });
  }

  // ---------- Hacker News ----------

  // "https://www.Example.org/a/b/" and "http://example.org/a/b" are one address here.
  function urlKey(value) {
    var match = /^https?:\/\/(?:www\.)?([^\s\/?#]+)([^\s]*)$/i.exec(String(value || '').trim());
    return match ? match[1].toLowerCase() + match[2].replace(/\/+$/, '') : '';
  }

  // Turns one search hit into a plain, validated object, or null to skip it. The search
  // is fuzzy, so a story counts only when its link is the article's own address.
  function readStory(hit, key, hidden) {
    var id = hit && (typeof hit.objectID === 'string' || typeof hit.objectID === 'number') ? String(hit.objectID) : '';
    if (!HN_ID_RE.test(id) || hidden[storyKey(id)] || urlKey(hit.url) !== key) { return null; }
    var created = typeof hit.created_at_i === 'number' ? new Date(hit.created_at_i * 1000) : null;
    return {
      id: id,
      url: HN_ITEM + id,
      title: clip(typeof hit.title === 'string' ? hit.title.trim() : '', MAX_TITLE).text || 'Hacker News thread',
      points: count(hit.points),
      comments: count(hit.num_comments),
      date: created && !isNaN(created.getTime()) ? created : null
    };
  }

  function renderStories(panel, stories, moreHref) {
    var list = el('ol', 'bair-discussion__list');
    stories.forEach(function (story) {
      var item = el('li', 'bair-discussion__item');
      var title = el('p', 'bair-discussion__story');
      title.appendChild(externalLink(story.url, story.title));
      item.appendChild(title);
      var foot = el('p', 'bair-discussion__foot');
      if (story.points) { foot.appendChild(el('span', '', plural(story.points, 'point', 'points'))); }
      if (story.comments) { foot.appendChild(el('span', '', plural(story.comments, 'comment', 'comments'))); }
      if (story.date) {
        var time = el('time', '', formatDate(story.date));
        time.dateTime = story.date.toISOString();
        foot.appendChild(time);
      }
      foot.appendChild(externalLink(story.url, 'View on Hacker News'));
      item.appendChild(foot);
      list.appendChild(item);
    });
    panel.appendChild(list);
    if (moreHref) { panel.appendChild(moreLink(moreHref, 'More threads on Hacker News')); }
  }

  function initHackerNews(section, hidden, report) {
    var group = section.querySelector('[data-bd-group="hn"]');
    if (!group || typeof fetch !== 'function') { return; }
    var counter = group.querySelector('[data-bd-count]');
    var panel = group.querySelector('[data-bd-panel]');
    var publicUrl = String(section.getAttribute('data-bd-url') || '').trim();
    var key = urlKey(publicUrl);
    if (!counter || !panel || !key) { return; }

    fetchJson(HN_API + '?query=' + encodeURIComponent(publicUrl) +
      '&restrictSearchableAttributes=url&tags=story&hitsPerPage=' + HN_LIMIT).then(function (data) {
      var seen = Object.create(null);
      var stories = (data && Array.isArray(data.hits) ? data.hits : []).map(function (hit) {
        return readStory(hit, key, hidden);
      }).filter(function (story) {
        if (!story || seen[story.id]) { return false; }
        seen[story.id] = true;
        return true;
      });
      if (!stories.length) { return; }
      stories.sort(function (a, b) { return b.points - a.points || b.comments - a.comments || byDate(b, a); });

      var points = stories.reduce(function (sum, story) { return sum + story.points; }, 0);
      var comments = stories.reduce(function (sum, story) { return sum + story.comments; }, 0);
      var totals = [];
      if (points) { totals.push(plural(points, 'point', 'points')); }
      if (comments) { totals.push(plural(comments, 'comment', 'comments')); }
      var threads = plural(stories.length, 'thread', 'threads');
      counter.textContent = [threads].concat(totals).join(', ');
      group.hidden = false;
      report('hn', points ? plural(points, 'point', 'points') : threads,
        (totals.length ? totals : [threads]).join(', ') + ' on Hacker News');
      onFirstOpen(group, function () {
        renderStories(panel, stories.slice(0, MAX_STORIES),
          stories.length > MAX_STORIES ? HN_SEARCH_PAGE + encodeURIComponent(publicUrl) : '');
      });
    }).catch(function () { /* a lookup that fails shows nothing */ });
  }

  // ---------- Share-row counts ----------

  // Returns report(key, text, label): each lookup hands in its total when it has one, and
  // the total shows beside that network's icon in the "Spread the word" row above the
  // comments (_includes/share_buttons.html). The count is a link down to the comments.
  function shareCounts(section) {
    var scope = (typeof section.closest === 'function' && section.closest('.standard-footer')) || document;
    return function (key, text, label) {
      var node = scope.querySelector('[data-share-count="' + key + '"]');
      if (!node || !text) { return; }
      node.textContent = text;
      node.title = label + '. See the comments.';
      node.setAttribute('aria-label', label + '. See the comments.');
      node.hidden = false;
    };
  }

  // ---------- X ----------

  var widgetsPromise = null;

  function loadWidgets() {
    if (widgetsPromise) { return widgetsPromise; }
    widgetsPromise = new Promise(function (resolve, reject) {
      var timer = setTimeout(function () { reject(new Error('timeout')); }, TIMEOUT_MS);
      var t = window.twttr = window.twttr || {};
      if (typeof t.ready !== 'function') {
        t._e = t._e || [];
        t.ready = function (callback) { t._e.push(callback); };
      }
      t.ready(function (twttr) { clearTimeout(timer); resolve(twttr); });
      if (!document.querySelector('script[src*="platform.twitter.com/widgets.js"]')) {
        var script = document.createElement('script');
        script.id = 'twitter-wjs';
        script.async = true;
        script.src = WIDGETS_SRC;
        script.onerror = function () { clearTimeout(timer); reject(new Error('blocked')); };
        document.head.appendChild(script);
      }
    });
    return widgetsPromise;
  }

  function initX(group, hidden) {
    var note = group.querySelector('[data-bd-note]');
    var items = Array.prototype.filter.call(group.querySelectorAll('[data-tweet-id]'), function (item) {
      var id = item.getAttribute('data-tweet-id');
      if (hidden[id] && item.parentNode) { item.parentNode.removeChild(item); return false; }
      return TWEET_ID_RE.test(id);
    });
    if (!items.length) { group.hidden = true; return; }

    function fail() {
      if (!note) { return; }
      note.textContent = 'The post could not be shown here. Use the link to read it on X.';
      note.hidden = false;
    }

    onFirstOpen(group, function () {
      loadWidgets().then(function (twttr) {
        if (!twttr || !twttr.widgets || typeof twttr.widgets.createTweet !== 'function') { throw new Error('no widgets'); }
        return Promise.all(items.map(function (item) {
          var holder = el('div', 'bair-discussion__embed');
          item.appendChild(holder);
          return twttr.widgets.createTweet(item.getAttribute('data-tweet-id'), holder, {
            conversation: 'none',   // a reply is shown without the post it answers
            dnt: true,
            align: 'left'
          }).then(function (node) {
            if (node) { item.className += ' is-embedded'; return true; }
            holder.parentNode.removeChild(holder);              // deleted or protected: keep the link
            return false;
          });
        }));
      }).then(function (results) {
        if (results.indexOf(true) === -1) { fail(); }
      }).catch(fail);
    });
  }

  // ---------- LinkedIn ----------

  // LinkedIn has no public way to read a post's comments or reactions; its own frame of
  // the one post named in the data file is all that can be shown.
  function initLinkedIn(group) {
    var urn = group.getAttribute('data-bd-linkedin-urn') || '';
    var holder = group.querySelector('[data-bd-frame]');
    if (!LINKEDIN_URN_RE.test(urn) || !holder) { group.hidden = true; return; }

    onFirstOpen(group, function () {
      var frame = document.createElement('iframe');
      frame.className = 'bair-discussion__frame';
      frame.title = 'LinkedIn post';
      frame.loading = 'lazy';
      frame.setAttribute('allowfullscreen', '');
      frame.src = LINKEDIN_EMBED + urn;
      holder.appendChild(frame);
    });
  }

  // ---------- start ----------

  function whenNear(node, callback) {
    if (typeof IntersectionObserver !== 'function') { callback(); return; }
    var observer = new IntersectionObserver(function (entries) {
      if (entries.some(function (entry) { return entry.isIntersecting; })) {
        observer.disconnect();
        callback();
      }
    }, { rootMargin: '600px 0px' });
    observer.observe(node);
  }

  function init(section) {
    if (section.getAttribute('data-bd-ready')) { return; }
    section.setAttribute('data-bd-ready', 'true');
    var hidden = readHiddenList(section);
    var x = section.querySelector('[data-bd-group="x"]');
    var linkedin = section.querySelector('[data-bd-group="linkedin"]');
    var report = shareCounts(section);
    if (x) { initX(x, hidden); }
    if (linkedin) { initLinkedIn(linkedin); }
    // Bluesky and Hacker News are asked only once the reader gets near the footer.
    // The section has no height while it is blank, so the whole footer is what is watched.
    whenNear((typeof section.closest === 'function' && section.closest('.standard-footer')) || section, function () {
      initBluesky(section, hidden, report);
      initHackerNews(section, hidden, report);
    });
  }

  function start() {
    Array.prototype.forEach.call(document.querySelectorAll('.bair-discussion'), init);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
