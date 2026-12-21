---
layout:     page
title:      Archive
permalink:  /archive/
---

Find an article within this site using search terms: 

<script>
  (function() {
    var cx = '000373180906647854396:quv89icw3um';
    var gcse = document.createElement('script');
    gcse.type = 'text/javascript';
    gcse.async = true;
    gcse.src = 'https://cse.google.com/cse.js?cx=' + cx;
    var s = document.getElementsByTagName('script')[0];
    s.parentNode.insertBefore(gcse, s);
  })();
</script>
<gcse:search></gcse:search>

## All Blog Posts in Reverse Chronological Order

{% for post in site.posts %}
  {% if post.visible %}
  * {% if post.draft_label %}<span class="post-draft-label post-draft-label--inline">{{ post.draft_label | escape }}{% if post.approval_label %} ({{ post.approval_label | escape }}){% endif %}</span>{% elsif post.display_date %}{{ post.display_date | date: "%d %b %Y" | escape }}{% else %}{{ post.date | date_to_string }}{% endif %} &raquo; [ {{ post.title }} ]({{ post.url | prepend:site.baseurl }})
  {% endif %}
{% endfor %}
