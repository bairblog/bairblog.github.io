# Usage: bundle exec ruby tools/build_cdc2026.rb /path/to/downloaded/program
# Input filenames: cdc26-day1.html through cdc26-day5.html from PaperPlaza.
require 'nokogiri'
require 'yaml'
require 'date'

base = 'https://css.paperplaza.net/conferences/conferences/CDC26/program/'
clean = ->(node) { node.text.encode('UTF-8').gsub(/[[:space:]\u00a0]+/, ' ').strip }
papers = {}
days = (1..5).map do |i|
  doc = Nokogiri::HTML(File.binread(File.join(ARGV.fetch(0), "cdc26-day#{i}.html")), nil, 'Windows-1252')
  url = "#{base}CDC26_ContentListWeb_#{i}.html"
  sessions = doc.css('table.trk').filter_map do |table|
    headers = table.css('.sHdr td:first-child')
    next if headers.empty?
    heading = clean.call(headers[0])
    match = heading.match(/\A(\S+)\s+(.+?),\s+(.+),\s+(\d\d:\d\d\s*-\s*\d\d:\d\d)\z/)
    raise "Unrecognized session: #{heading}" unless match
    code, type, venue, time = match.captures
    title = clean.call(headers[1])
    anchor = headers[0].at_css('a[name]')['name']
    chairs = table.css('tr').filter_map do |row|
      next if row['data-paper-anchor']
      cells = row.css('td')
      next unless cells.size == 2 && clean.call(cells[0]).match?(/\A(?:Co-)?Chair:/i) && clean.call(cells[1]).match?(/berkeley/i)
      clean.call(cells[0])
    end
    items = table.css('tr.pHdr').filter_map do |row|
      pa = row['data-paper-anchor']
      rows = table.css("tr[data-paper-anchor='#{pa}']")
      authors = rows.select { |r| r['class'] == 'author-row' }
      next unless authors.any? { |r| clean.call(r.css('td')[1]).match?(/berkeley/i) }
      ttl = rows.filter_map { |r| r.at_css('.pTtl') }.first
      id = row.at_css('input')['name'].delete_prefix('modify')
      names = authors.map { |r| clean.call(r.css('td')[0]).split(', ', 2).reverse.join(' ') }
      paper_time = clean.call(row.css('td')[0])
      if i == 1
        { 'speaker' => names.join(', '), 'talk' => clean.call(ttl), 'source' => { 'text' => 'Official workshop listing', 'url' => "#{url}##{pa}" } }
      else
        papers[id] ||= { 'title' => clean.call(ttl), 'authors' => names.join(', '), 'url' => "#{url}##{pa}", 'first_at' => "December #{13+i} · #{code}", 'sources' => [] }
        { 'paper' => id, 'board' => paper_time }
      end
    end
    next if items.empty? && chairs.empty?
    kind = i == 1 ? 'workshop' : (type.match?(/poster/i) ? 'poster' : 'oral')
    { 'id' => anchor, 'kind' => kind, 'time' => time.gsub(/\s*-\s*/, '–'), 'time_note' => 'HST', 'tag' => "#{type} · #{code}", 'title' => title, 'venue' => venue, 'chair' => chairs.join(' · '), 'items' => items, 'program_link' => { 'text' => 'Official session details', 'url' => "#{url}##{anchor}" } }
  end
  date = Date.new(2026, 12, 13+i)
  { 'id' => "dec-#{date.day}", 'date' => date.day.to_s, 'name' => date.strftime('%A'), 'eyebrow' => i == 1 ? 'Workshops' : 'Main conference', 'count' => "#{sessions.size} session#{sessions.size == 1 ? '' : 's'}", 'sessions' => sessions }
end
data = {
  'meta' => ['December 15–18, 2026', 'Honolulu, Hawaiʻi', 'All times HST · UTC−10'],
  'nav_note' => 'Workshops Dec 14 · Main conference Dec 15–18',
  'stats' => [ { 'num' => papers.size.to_s, 'label' => 'Papers', 'sub' => 'With Berkeley-affiliated authors' }, { 'num' => days.sum { |d| d['sessions'].size }.to_s, 'label' => 'Sessions', 'sub' => 'Including Berkeley chair roles' }, { 'num' => '4', 'label' => 'Conference days', 'sub' => 'December 15–18' }, { 'num' => '1', 'label' => 'Workshop day', 'sub' => 'December 14' } ],
  'updated' => 'Program retrieved December 14, 2026',
  'notes' => [ 'All times are local to Honolulu (HST, UTC−10). Session windows appear at left; individual paper times and program identifiers appear above each title.', '<strong>Paper inclusion:</strong> At least one author is listed with a Berkeley affiliation in the official program; joint affiliations qualify. Berkeley-affiliated session chairs and workshop organizers listed in that program are also included.', 'The official program is tentative and subject to change. Consult the linked session pages for updates. Session labels follow PaperPlaza, including RI (rapid interactive) sessions.' ],
  'days' => days, 'papers' => papers,
  'footer' => ['This schedule was compiled from the five daily pages of the official CDC 2026 program. Full author lists are shown on each paper’s first appearance; repeat presentations link back to that list.', 'Inclusion follows the Berkeley affiliations recorded in the program, rather than a separate verification of BAIR membership. Workshop coverage is limited to Berkeley participation listed in the official daily program; additional workshop speakers may appear on individual workshop websites.'],
  'footer_links' => [{ 'text' => 'CDC 2026', 'url' => 'https://cdc2026.ieeecss.org/' }, { 'text' => 'Program at a glance', 'url' => "#{base}CDC26_ProgramAtAGlanceWeb.html" }]
}
File.write('_data/cdc2026.yml', "# Source: #{base}\n# Retrieved December 14, 2026; regenerate with tools/build_cdc2026.rb.\n" + data.to_yaml)
puts "#{papers.size} unique papers; #{days.sum { |d| d['sessions'].size }} sessions"
